// #1601 relocation debt — re-homed from the pre-#1521 monolith fixture
// `tests/src_modules/smooths/smooth_design_assembly_constraint_tests.rs`. #1601
// (commit 28bab3753) unbroke the `gam-terms --lib` test build by commenting out
// the `include!` of this file in `gam_terms::smooth::tests` (gam-solve/gam-models
// depend on gam-terms, so its `crate::solver`/`crate::estimate` bodies can never
// compile there) and parked the body "for relocation". The relocation never
// happened: `tests/src_modules/` was `mod`'d into NO test binary, so these 88
// design-assembly / constraint / IFT-cache regression guards have been silently
// dead since #1601. They belong HERE: their private driver deps
// (`build_term_collection_design`, `freeze_term_collection_from_design`,
// `FrozenTermCollectionIncrementalRealizer`) live in this `drivers` module
// post-carve, and the cross-crate `crate::` paths the fixture used are rewritten to their carved
// homes (`gam_solve::`, `gam_terms::`, `gam_problem::`, `gam_linalg::`,
// `gam_problem::custom_family::`). Self-contained `#[cfg(test)] mod`, so it adds nothing to
// the non-test build.
#[cfg(test)]
mod design_assembly_constraint_tests {
    use super::*;
    use super::test_support::SingleBlockExactJointDesignCacheTestExt;
    // The bespoke basis spec types this fixture builds designs from. `CenterStrategy`
    // and `MaternIdentifiability` already arrive via `super::*` (the drivers'
    // explicit `gam_terms::basis` import), so re-listing them here would collide
    // (E0252); every other name is pulled in explicitly.
    use gam_terms::basis::{BSplineBasisSpec, BSplineBoundaryConditions, BSplineIdentifiability, BSplineKnotSpec, DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec, OperatorPenaltySpec, MaternBasisSpec, MaternNu, OneDimensionalBoundary, SpatialIdentifiability, ThinPlateBasisSpec, build_bspline_basis_1d};
    use ndarray::array;
    use rand::RngExt as _;
    use rand::SeedableRng as _;
    use rand::rngs::StdRng;

// `pub(super)` so the sibling re-homed fixture `adaptive_bounded_duchon_tests`
// (the other #1601 orphan that shared this monolith helper) resolves it through
// the `drivers` parent scope instead of duplicating the setup.
pub(super) fn two_block_exact_joint_hyper_setup(
    data: ArrayView2<'_, f64>,
    meanspec: &TermCollectionSpec,
    noisespec: &TermCollectionSpec,
) -> ExactJointHyperSetup {
    let mean_terms = spatial_length_scale_term_indices(meanspec);
    let noise_terms = spatial_length_scale_term_indices(noisespec);
    let mean_dims_per_term = spatial_dims_per_term(meanspec, &mean_terms);
    let noise_dims_per_term = spatial_dims_per_term(noisespec, &noise_terms);
    let mean_use_aniso = has_aniso_terms(meanspec, &mean_terms);
    let noise_use_aniso = has_aniso_terms(noisespec, &noise_terms);
    let mean_log_kappa = if mean_use_aniso {
        SpatialLogKappaCoords::from_length_scales_aniso(meanspec, &mean_terms)
    } else {
        SpatialLogKappaCoords::from_length_scales(meanspec, &mean_terms)
    };
    let noise_log_kappa = if noise_use_aniso {
        SpatialLogKappaCoords::from_length_scales_aniso(noisespec, &noise_terms)
    } else {
        SpatialLogKappaCoords::from_length_scales(noisespec, &noise_terms)
    };
    let dims_per_term = mean_log_kappa
        .dims_per_term()
        .iter()
        .copied()
        .chain(noise_log_kappa.dims_per_term().iter().copied())
        .collect::<Vec<_>>();
    assert_eq!(
        dims_per_term,
        mean_dims_per_term
            .iter()
            .copied()
            .chain(noise_dims_per_term.iter().copied())
            .collect::<Vec<_>>()
    );
    let log_kappa0 = SpatialLogKappaCoords::new_with_dims(
        Array1::from_iter(
            mean_log_kappa
                .as_array()
                .iter()
                .chain(noise_log_kappa.as_array().iter())
                .copied(),
        ),
        dims_per_term.clone(),
    );
    // The production search box of each block, concatenated in block order.
    let mean_dims = mean_log_kappa.dims_per_term().to_vec();
    let noise_dims = noise_log_kappa.dims_per_term().to_vec();
    let concatenated = |mean: SpatialLogKappaCoords, noise: SpatialLogKappaCoords| {
        SpatialLogKappaCoords::new_with_dims(
            Array1::from_iter(mean.as_array().iter().chain(noise.as_array().iter()).copied()),
            dims_per_term.clone(),
        )
    };
    let lower = concatenated(
        SpatialLogKappaCoords::lower_bounds_aniso_from_data(data, meanspec, &mean_terms, &mean_dims)
            .expect("mean-block spatial search box"),
        SpatialLogKappaCoords::lower_bounds_aniso_from_data(data, noisespec, &noise_terms, &noise_dims)
            .expect("noise-block spatial search box"),
    );
    let upper = concatenated(
        SpatialLogKappaCoords::upper_bounds_aniso_from_data(data, meanspec, &mean_terms, &mean_dims)
            .expect("mean-block spatial search box"),
        SpatialLogKappaCoords::upper_bounds_aniso_from_data(data, noisespec, &noise_terms, &noise_dims)
            .expect("noise-block spatial search box"),
    );
    ExactJointHyperSetup::new(
        Array1::zeros(0),
        Array1::zeros(0),
        Array1::zeros(0),
        log_kappa0,
        lower,
        upper,
    )
}

fn max_abs_diff_matrix(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn assert_frozen_replay_matches_fit(
    data: ArrayView2<'_, f64>,
    spec: &TermCollectionSpec,
    label: &str,
) {
    let fit_design = build_term_collection_design(data, spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "fit-time design", e));
    let frozen =
        freeze_term_collection_from_design(spec, &fit_design).unwrap_or_else(|e| panic!("{} failed: {:?}", "freeze term collection", e));
    let replay_design = build_term_collection_design(data, &frozen).unwrap_or_else(|e| panic!("{} failed: {:?}", "replay design", e));
    let fit_dense = fit_design.design.to_dense();
    let replay_dense = replay_design.design.to_dense();
    let max_abs = max_abs_diff_matrix(&fit_dense, &replay_dense);
    if max_abs > 1e-10 {
        // The `duchon` arm's difference is BIT-STABLE across runs (measured:
        // five runs, one distinct value `4.738869852083383e-10`), so this is a
        // specific term computed differently on the two paths, not arithmetic
        // drift. A scalar `max_abs` cannot say WHICH term. Name the column, and
        // the column names the basis function; the offending columns are then
        // matched against what the frozen path replays that the fit path
        // recomputes. Thin-plate and matern pass the same bar, so whatever this
        // is lives in the Duchon-only artifacts.
        // Compare every replayed matrix, so that the one that differs names itself.
        let matrix_notes = {
            let mats = |d: &TermCollectionDesign| -> Vec<(&'static str, Option<Array2<f64>>)> {
                match &d.smooth.terms[0].metadata {
                    BasisMetadata::Duchon {
                        centers,
                        identifiability_transform,
                        operator_collocation_points,
                        radial_reparam,
                        aniso_log_scales,
                        ..
                    } => vec![
                        // The ONE replayed artifact the matrix sweep missed, and
                        // the only one whose two paths take DIFFERENT BRANCHES:
                        // the fit spec carries `aniso_log_scales: None` so
                        // `auto_seed_aniso_contrasts(centers, None)` DERIVES them,
                        // while `design_freezing` sets
                        // `s.aniso_log_scales = meta_aniso.clone()` so the replay
                        // USES the stored values. Bit-identical centers do not
                        // imply a bit-identical seed. Rendered as a 1xN row so it
                        // reuses the same comparison.
                        (
                            "aniso_log_scales",
                            aniso_log_scales.as_ref().map(|v| {
                                Array2::from_shape_vec((1, v.len()), v.clone())
                                    .expect("1xN aniso row")
                            }),
                        ),
                        ("centers", Some(centers.clone())),
                        ("identifiability_transform", identifiability_transform.clone()),
                        ("operator_collocation_points", operator_collocation_points.clone()),
                        ("radial_reparam", radial_reparam.clone()),
                    ],
                    BasisMetadata::ThinPlate {
                        centers,
                        identifiability_transform,
                        radial_reparam,
                        ..
                    } => vec![
                        ("centers", Some(centers.clone())),
                        ("identifiability_transform", identifiability_transform.clone()),
                        ("radial_reparam", radial_reparam.clone()),
                    ],
                    _ => vec![],
                }
            };
            let (a, b) = (mats(&fit_design), mats(&replay_design));
            a.into_iter()
                .zip(b)
                .map(|((name, x), (_, y))| match (x, y) {
                    (Some(x), Some(y)) if x.dim() == y.dim() => {
                        let worst = x
                            .iter()
                            .zip(y.iter())
                            .map(|(&p, &q)| (p - q).abs())
                            .fold(0.0_f64, f64::max);
                        let bitwise =
                            x.iter().zip(y.iter()).all(|(&p, &q)| p.to_bits() == q.to_bits());
                        format!("{name}{:?} bit_identical={bitwise} max|Δ|={worst:.6e}", x.dim())
                    }
                    (Some(x), Some(y)) => {
                        format!("{name} SHAPE {:?} -> {:?}", x.dim(), y.dim())
                    }
                    (Some(x), None) => format!("{name}{:?} -> None", x.dim()),
                    (None, Some(y)) => format!("{name} None -> {:?}", y.dim()),
                    (None, None) => format!("{name} absent both"),
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let reparam_note = {
            let pick = |d: &TermCollectionDesign| match &d.smooth.terms[0].metadata {
                BasisMetadata::Duchon { radial_reparam, .. } => radial_reparam.clone(),
                BasisMetadata::ThinPlate { radial_reparam, .. } => radial_reparam.clone(),
                _ => None,
            };
            match (pick(&fit_design), pick(&replay_design)) {
                (Some(a), Some(b)) if a.dim() == b.dim() => {
                    let worst = a
                        .iter()
                        .zip(b.iter())
                        .map(|(&x, &y)| (x - y).abs())
                        .fold(0.0_f64, f64::max);
                    let bitwise = a
                        .iter()
                        .zip(b.iter())
                        .all(|(&x, &y)| x.to_bits() == y.to_bits());
                    format!(
                        "; radial_reparam V {:?}: bit_identical={bitwise}, max|Δ|={worst:.6e}",
                        a.dim()
                    )
                }
                (Some(a), Some(b)) => {
                    format!("; radial_reparam V SHAPE CHANGED {:?} -> {:?}", a.dim(), b.dim())
                }
                (Some(a), None) => format!("; radial_reparam V {:?} -> None on replay", a.dim()),
                (None, Some(b)) => format!("; radial_reparam V None -> {:?} on replay", b.dim()),
                (None, None) => "; radial_reparam V absent on both paths".to_string(),
            }
        };
        assert_eq!(fit_dense.dim(), replay_dense.dim());
        let (rows, cols) = fit_dense.dim();
        let mut per_column: Vec<(usize, f64, usize)> = (0..cols)
            .map(|c| {
                let mut worst = 0.0_f64;
                let mut worst_row = 0usize;
                for r in 0..rows {
                    let d = (fit_dense[[r, c]] - replay_dense[[r, c]]).abs();
                    if d > worst {
                        worst = d;
                        worst_row = r;
                    }
                }
                (c, worst, worst_row)
            })
            .filter(|(_, worst, _)| *worst > 1e-10)
            .collect();
        per_column.sort_by(|a, b| b.1.total_cmp(&a.1));
        let offenders: Vec<String> = per_column
            .iter()
            .take(8)
            .map(|(c, worst, r)| {
                format!(
                    "col {c}: |Δ|={worst:.6e} at row {r} (fit={:.17e}, replay={:.17e})",
                    fit_dense[[*r, *c]],
                    replay_dense[[*r, *c]]
                )
            })
            .collect();
        panic!(
            "{label} frozen replay changed realized design: max_abs={max_abs} \
             over a {rows}x{cols} design; {} of {cols} columns exceed 1e-10. \
             Worst columns: [{}]{reparam_note}; replayed matrices: {matrix_notes}",
            per_column.len(),
            offenders.join("; ")
        );
    }
}

fn max_abs_diff_vector(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

// `pub(super)` — shared with the sibling `adaptive_bounded_duchon_tests` #1601
// re-home (its freeze/cache-rebuild pins compare two designs column-for-column).
/// The largest disagreement two assemblies of the SAME exact matrix can leave
/// (gam#2959): each entry is a sum of at most `count` rounded terms whose size
/// is bounded by the largest entry either side carries, so the two results
/// differ by at most `count·ε·scale` (`accumulation_band` with the operand
/// scale read from the matrices themselves). A disagreement above that band is
/// a real difference between the two assemblies, not rounding.
fn two_assembly_band(left: impl Iterator<Item = f64>, right: impl Iterator<Item = f64>, count: usize) -> f64 {
    let scale = left.chain(right).fold(0.0_f64, |acc, value| acc.max(value.abs()));
    count as f64 * f64::EPSILON * scale
}

pub(super) fn assert_term_collection_designs_match(
    left: &TermCollectionDesign,
    right: &TermCollectionDesign,
    label: &str,
) {
    let left_design = left.design.to_dense();
    let right_design = right.design.to_dense();
    let design_diff = max_abs_diff_matrix(&left_design, &right_design);
    let design_band = two_assembly_band(
        left_design.iter().copied(),
        right_design.iter().copied(),
        left_design.ncols(),
    );
    if design_diff > design_band {
        // Whether the two designs span the same column space, which tells a chart
        // change (same functions, other columns) from a different design: the
        // residual of `right` after projecting onto `left`'s span, relative to it.
        use gam_linalg::faer_ndarray::FaerSvd;
        let span_residual = match left_design.svd(true, false) {
            Ok((Some(u), singular, _)) => {
                let top = singular.iter().fold(0.0_f64, |acc, v| acc.max(*v));
                let rank = singular
                    .iter()
                    .filter(|v| **v > top * f64::EPSILON * left_design.nrows() as f64)
                    .count();
                let basis = u.slice(ndarray::s![.., ..rank]).to_owned();
                let projected = basis.dot(&basis.t().dot(&right_design));
                let residual = &right_design - &projected;
                let norm = |m: &ndarray::Array2<f64>| m.iter().map(|v| v * v).sum::<f64>().sqrt();
                format!(
                    "{:e} (left rank {rank} of {})",
                    norm(&residual) / norm(&right_design).max(f64::MIN_POSITIVE),
                    left_design.ncols()
                )
            }
            _ => "unavailable (SVD failed)".to_string(),
        };
        // SAFETY: test helper; two assemblies of one design that disagree past
        // their band are the defect the calling test exists to report.
        panic!(
            "{label} design mismatch max_abs={design_diff:e} exceeds the two-assembly band \
             {design_band:e}; right's residual off left's column span {span_residual}"
        );
    }
    assert_eq!(
        left.penalties.len(),
        right.penalties.len(),
        "{label} penalty count mismatch"
    );
    for (idx, (lp, rp)) in left
        .penalties
        .iter()
        .zip(right.penalties.iter())
        .enumerate()
    {
        assert_eq!(
            lp.col_range, rp.col_range,
            "{label} penalty {idx} col_range mismatch"
        );
        let penalty_diff = max_abs_diff_matrix(&lp.local, &rp.local);
        let penalty_band =
            two_assembly_band(lp.local.iter().copied(), rp.local.iter().copied(), lp.local.ncols());
        assert!(
            penalty_diff <= penalty_band,
            "{label} penalty {idx} mismatch max_abs={penalty_diff:e} exceeds the two-assembly band {penalty_band:e}"
        );
    }
    assert_eq!(
        left.nullspace_dims, right.nullspace_dims,
        "{label} nullspace dims mismatch"
    );
    assert_eq!(
        left.penaltyinfo.len(),
        right.penaltyinfo.len(),
        "{label} penaltyinfo length mismatch"
    );
    for (idx, (linfo, rinfo)) in left
        .penaltyinfo
        .iter()
        .zip(right.penaltyinfo.iter())
        .enumerate()
    {
        assert_eq!(
            linfo.termname, rinfo.termname,
            "{label} penaltyinfo termname mismatch at {idx}"
        );
        assert_eq!(
            linfo.penalty.source, rinfo.penalty.source,
            "{label} penalty source mismatch at {idx}"
        );
        assert_eq!(
            linfo.penalty.effective_rank, rinfo.penalty.effective_rank,
            "{label} penalty rank mismatch at {idx}"
        );
        let normalization_band = two_assembly_band(
            std::iter::once(linfo.penalty.normalization_scale),
            std::iter::once(rinfo.penalty.normalization_scale),
            1,
        );
        assert!(
            (linfo.penalty.normalization_scale - rinfo.penalty.normalization_scale).abs()
                <= normalization_band,
            "{label} penalty normalization mismatch at {idx}: {} vs {}",
            linfo.penalty.normalization_scale,
            rinfo.penalty.normalization_scale
        );
    }
    match (
        left.linear_constraints.as_ref(),
        right.linear_constraints.as_ref(),
    ) {
        (Some(c_left), Some(c_right)) => {
            let a_diff = max_abs_diff_matrix(&c_left.a, &c_right.a);
            let b_diff = max_abs_diff_vector(&c_left.b, &c_right.b);
            let a_band =
                two_assembly_band(c_left.a.iter().copied(), c_right.a.iter().copied(), c_left.a.ncols());
            let b_band = two_assembly_band(c_left.b.iter().copied(), c_right.b.iter().copied(), 1);
            assert!(
                a_diff <= a_band,
                "{label} linear-constraint A mismatch max_abs={a_diff:e} exceeds the two-assembly band {a_band:e}"
            );
            assert!(
                b_diff <= b_band,
                "{label} linear-constraint b mismatch max_abs={b_diff:e} exceeds the two-assembly band {b_band:e}"
            );
        }
        (None, None) => {}
        _ => panic!("{label} linear-constraint presence mismatch"),
    }
}

/// The design a collection-gauged term realizes at a moved ψ, spelled without
/// the realizer. A frozen spec's rebuild at ψ is `X(ψ)·Q·T0 − C·R(ψ₀)`: it replays
/// the row-space correction derived at the reference ψ₀, which is the
/// non-orthogonal pair #2747 retired. `T0`, `Q` and `C` are ψ-independent and
/// `R` is re-derived at every realization (#2747, #2760), so the realized block
/// is `P_C·X(ψ)·Q·T0`. Projecting the rebuild off `C` removes the stale correction
/// (`P_C·C = 0`) and leaves exactly that block.
fn frozen_rebuild_in_collection_gauge(
    rebuilt: &TermCollectionDesign,
    collection: &TermCollectionDesign,
    term_idx: usize,
    label: &str,
) -> TermCollectionDesign {
    let gauge = collection.smooth.terms[term_idx]
        .collection_gauge
        .as_ref()
        .unwrap_or_else(|| {
            panic!("{label}: the collection decided no gauge for term {term_idx}, so this pin exercises nothing")
        });
    let range = orthonormal_column_range(&gauge.constraint_block);
    let smooth_start = rebuilt.design.ncols() - rebuilt.smooth.total_smooth_cols();
    let coeff_range = rebuilt.smooth.terms[term_idx].coeff_range.clone();
    let columns = (smooth_start + coeff_range.start)..(smooth_start + coeff_range.end);
    let mut dense = rebuilt.design.to_dense();
    let block = dense.slice(s![.., columns.clone()]).to_owned();
    let projected = &block - &range.dot(&range.t().dot(&block));
    dense.slice_mut(s![.., columns]).assign(&projected);
    let mut reference = rebuilt.clone();
    reference.design = DesignMatrix::from(dense);
    reference
}

/// Orthonormal basis of the column space of `c` by twice-iterated Gram-Schmidt.
/// A column whose residual is within `n·ε` of its own norm is dependent.
fn orthonormal_column_range(c: &Array2<f64>) -> Array2<f64> {
    let n = c.nrows();
    let mut basis: Vec<Array1<f64>> = Vec::with_capacity(c.ncols());
    for column in c.columns() {
        let original_norm = column.dot(&column).sqrt();
        let mut v = column.to_owned();
        for _ in 0..2 {
            for q in &basis {
                let coefficient = q.dot(&v);
                v.scaled_add(-coefficient, q);
            }
        }
        let norm = v.dot(&v).sqrt();
        if norm > n as f64 * f64::EPSILON * original_norm {
            basis.push(v / norm);
        }
    }
    let mut range = Array2::<f64>::zeros((n, basis.len()));
    for (j, q) in basis.iter().enumerate() {
        range.column_mut(j).assign(q);
    }
    range
}

#[test]
fn a_frozen_thin_plate_with_fewer_centers_than_quadratics_replays() {
    // The thin plate of five covariates leaves 21 polynomials free. Ten centers leave the
    // lines free and keep the kernel.
    let mut rng = StdRng::seed_from_u64(20260504);
    let n = 200usize;
    let mut data = Array2::<f64>::zeros((n, 5));
    for i in 0..n {
        for j in 0..5 {
            data[[i, j]] = rng.random_range(-1.0..1.0);
        }
    }
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "tps(pc1, pc2, pc3, pc4, pc5)".to_string(),
            basis: SmoothBasisSpec::ThinPlate {
                feature_cols: vec![0, 1, 2, 3, 4],
                spec: ThinPlateBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 10 },
                    length_scale: 1.0,
                    double_penalty: false,
                    identifiability: SpatialIdentifiability::default(),
                    radial_reparam: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };

    let fit_design = build_term_collection_design(data.view(), &spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "fit-time design", e));
    let BasisMetadata::ThinPlate { centers, .. } = &fit_design.smooth.terms[0].metadata else {
        panic!("a thin plate became {:?}", fit_design.smooth.terms[0].metadata);
    };
    assert_eq!(centers.nrows(), 10);

    let frozen = freeze_term_collection_from_design(&spec, &fit_design).expect("a frozen spec");
    let replay_design =
        build_term_collection_design(data.view(), &frozen).expect("the replayed design");
    let max_abs = fit_design
        .design
        .to_dense()
        .iter()
        .zip(replay_design.design.to_dense().iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs <= 1e-10,
        "the replayed design is off by {max_abs}"
    );
}

#[test]
fn spatial_smooth_columns_do_not_duplicate_global_intercept() {
    let data = array![
        [0.0, 0.0],
        [0.2, 0.1],
        [0.4, 0.3],
        [0.6, 0.6],
        [0.8, 0.7],
        [1.0, 1.0],
    ];
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "tps_xy".to_string(),
            basis: SmoothBasisSpec::ThinPlate {
                feature_cols: vec![0, 1],
                spec: ThinPlateBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 4 },
                    length_scale: 1.0,
                    double_penalty: false,
                    identifiability: SpatialIdentifiability::default(),
                    radial_reparam: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };

    let design = build_term_collection_design(data.view(), &spec).unwrap();
    let design_dense = design.design.to_dense();
    let smooth_start = 1usize;
    let smooth_end = smooth_start + design.smooth.total_smooth_cols();
    for col in smooth_start..smooth_end {
        let is_all_ones = design_dense
            .column(col)
            .iter()
            .all(|&v: &f64| (v - 1.0).abs() < 1e-12);
        assert!(
            !is_all_ones,
            "smooth column {col} unexpectedly duplicated intercept"
        );
    }
}

#[test]
fn spatial_option5_is_orthogonal_to_parametric_block() {
    let data = array![
        [0.0, 0.1],
        [0.2, 0.0],
        [0.3, 0.4],
        [0.5, 0.2],
        [0.7, 0.9],
        [1.0, 0.8],
    ];
    let spec = TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: "lin_x0".to_string(),
            feature_cols: vec![0],
            double_penalty: false,
            coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "tps_xy".to_string(),
            basis: SmoothBasisSpec::ThinPlate {
                feature_cols: vec![0, 1],
                spec: ThinPlateBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 4 },
                    length_scale: 1.0,
                    double_penalty: false,
                    identifiability: SpatialIdentifiability::OrthogonalToParametric,
                    radial_reparam: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };

    let design = build_term_collection_design(data.view(), &spec).unwrap();
    let design_dense = design.design.to_dense();
    let n = data.nrows();
    let mut c = Array2::<f64>::zeros((n, 2));
    c.column_mut(0).fill(1.0);
    c.column_mut(1).assign(&data.column(0));
    let smooth_start = 1 + spec.linear_terms.len();
    let b = design_dense
        .slice(s![
            ..,
            smooth_start..(smooth_start + design.smooth.total_smooth_cols())
        ])
        .to_owned();
    let cross = b.t().dot(&c);
    let num = cross.iter().map(|v| v * v).sum::<f64>().sqrt();
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let c_norm = c.iter().map(|v| v * v).sum::<f64>().sqrt();
    let rel = num / (b_norm * c_norm).max(1e-300);
    assert!(
        rel <= 1e-10,
        "smooth residual against model-owned parametric block too large: {rel}"
    );
}

#[test]
fn overlapping_linear_term_residualizes_bspline_smooth() {
    let data = array![
        [0.0],
        [0.1],
        [0.2],
        [0.3],
        [0.4],
        [0.5],
        [0.6],
        [0.7],
        [0.8],
        [0.9],
        [1.0],
    ];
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
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "s_x".to_string(),
            basis: SmoothBasisSpec::BSpline1D {
                feature_col: 0,
                spec: BSplineBasisSpec {
                    degree: 3,
                    penalty_order: 2,
                    knotspec: BSplineKnotSpec::Generate {
                        data_range: (0.0, 1.0),
                        num_internal_knots: 4,
                    },
                    double_penalty: false,
                    identifiability: BSplineIdentifiability::default(),
                    boundary: OneDimensionalBoundary::Open,
                    boundary_conditions: BSplineBoundaryConditions::default(),
                },
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };

    let design = build_term_collection_design(data.view(), &spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "bspline design", e));
    let mut c = Array2::<f64>::zeros((data.nrows(), 2));
    c.column_mut(0).fill(1.0);
    c.column_mut(1).assign(&data.column(0));
    let rel = orthogonality_relative_residual_for_design(&design.smooth.term_designs[0], c.view())
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "orthogonality residual", e));
    assert!(
        rel <= 1e-10,
        "B-spline smooth should be orthogonal to [1, x] when linear(x) is present; rel={rel}"
    );
}

#[test]
fn hierarchical_smooth_ownership_is_order_independent_for_bspline_and_duchon() {
    let data = array![
        [0.00, 0.00],
        [0.10, 0.15],
        [0.18, 0.30],
        [0.27, 0.10],
        [0.35, 0.55],
        [0.46, 0.25],
        [0.54, 0.70],
        [0.63, 0.40],
        [0.72, 0.85],
        [0.81, 0.60],
        [0.90, 0.95],
        [1.00, 0.75],
    ];

    let bspline_term = SmoothTermSpec {
            frozen_parametric_residualization: None,
        name: "s_x".to_string(),
        basis: SmoothBasisSpec::BSpline1D {
            feature_col: 0,
            spec: BSplineBasisSpec {
                degree: 3,
                penalty_order: 2,
                knotspec: BSplineKnotSpec::Generate {
                    data_range: (0.0, 1.0),
                    num_internal_knots: 5,
                },
                double_penalty: false,
                identifiability: BSplineIdentifiability::default(),
                boundary: OneDimensionalBoundary::Open,
                boundary_conditions: BSplineBoundaryConditions::default(),
            },
        },
        shape: ShapeConstraint::None.into(),
    };
    let duchon_term = SmoothTermSpec {
            frozen_parametric_residualization: None,
        name: "duchon_xy".to_string(),
        basis: SmoothBasisSpec::Duchon {
            feature_cols: vec![0, 1],
            spec: DuchonBasisSpec {
                radial_reparam: None,
                periodic: None,
                center_strategy: CenterStrategy::FarthestPoint { num_centers: 6 },
                length_scale: Some(gam_terms::basis::MaternLengthScale::fixed(1.0)),
                power: 5.0,
                nullspace_order: DuchonNullspaceOrder::Linear,
                identifiability: SpatialIdentifiability::default(),
                aniso_log_scales: None,
                operator_penalties: DuchonOperatorPenaltySpec::default(),
                boundary: OneDimensionalBoundary::Open,
            },
            input_scale: None,
        },
        shape: ShapeConstraint::None.into(),
    };

    let spec_a = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![duchon_term.clone(), bspline_term.clone()],
        level: Default::default(),
    };
    let spec_b = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![bspline_term, duchon_term],
        level: Default::default(),
    };

    let design_a = build_term_collection_design(data.view(), &spec_a).unwrap_or_else(|e| panic!("{} failed: {:?}", "design a", e));
    let design_b = build_term_collection_design(data.view(), &spec_b).unwrap_or_else(|e| panic!("{} failed: {:?}", "design b", e));

    for design in [&design_a, &design_b] {
        let owner_idx = design
            .smooth
            .terms
            .iter()
            .position(|term| term.name == "s_x")
            .unwrap_or_else(|| panic!("{} failed", "owner term"));
        let target_idx = design
            .smooth
            .terms
            .iter()
            .position(|term| term.name == "duchon_xy")
            .unwrap_or_else(|| panic!("{} failed", "target term"));
        let owner_dense = design.smooth.term_designs[owner_idx].to_dense();
        let rel = orthogonality_relative_residual_for_design(
            &design.smooth.term_designs[target_idx],
            owner_dense.view(),
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "orthogonality residual", e));
        assert!(
            rel <= 1e-10,
            "multivariate Duchon term should be residualized against owned 1D spline space; rel={rel}"
        );
    }

    let duchon_a_idx = design_a
        .smooth
        .terms
        .iter()
        .position(|term| term.name == "duchon_xy")
        .unwrap_or_else(|| panic!("{} failed", "duchon in design a"));
    let duchon_b_idx = design_b
        .smooth
        .terms
        .iter()
        .position(|term| term.name == "duchon_xy")
        .unwrap_or_else(|| panic!("{} failed", "duchon in design b"));
    let duchon_a = design_a.smooth.term_designs[duchon_a_idx].to_dense();
    let duchon_b = design_b.smooth.term_designs[duchon_b_idx].to_dense();
    assert_eq!(duchon_a.dim(), duchon_b.dim());
    let max_abs = duchon_a
        .iter()
        .zip(duchon_b.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs <= 1e-10,
        "hierarchical ownership should not depend on user term order; max_abs={max_abs}"
    );
}

#[test]
fn spatial_frozen_transform_rebuild_is_exact_on_trainingrows() {
    let data = array![
        [0.0, 0.1],
        [0.2, 0.0],
        [0.3, 0.4],
        [0.5, 0.2],
        [0.7, 0.9],
        [1.0, 0.8],
    ];
    let fitspec = TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: "lin_x0".to_string(),
            feature_cols: vec![0],
            double_penalty: false,
            coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "tps_xy".to_string(),
            basis: SmoothBasisSpec::ThinPlate {
                feature_cols: vec![0, 1],
                spec: ThinPlateBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 4 },
                    length_scale: 1.0,
                    double_penalty: false,
                    identifiability: SpatialIdentifiability::OrthogonalToParametric,
                    radial_reparam: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    let fit_design = build_term_collection_design(data.view(), &fitspec).unwrap();
    let term_meta = &fit_design.smooth.terms[0].metadata;
    // `input_scale` is not optional here, and omitting it was this test's own
    // bug (#2636 family). `BasisMetadata::ThinPlate` declares that `centers`
    // live in the STANDARDIZED frame while `length_scale` is in ORIGINAL units,
    // and `standardize_euclidean_frame` divides the centers only when the field
    // is `None`. Rebuilding with `None` divides the already-standardized centers
    // a second time — which is what this test was measuring as
    // `max_abs=1.4952067936546536`, not a defect in the frozen path.
    //
    // The production freezing path never does this: `design_freezing.rs` sets
    // `*input_scale = Some(*metadata_scale)` on exactly this rebuild. Carrying
    // the stored scale here makes the test replay what production replays.
    let (centers, length_scale, z, input_scale) = match term_meta {
        BasisMetadata::ThinPlate {
            centers,
            length_scale,
            identifiability_transform,
            input_scale,
            ..
        } => (
            centers.clone(),
            length_scale.original_value(),
            identifiability_transform
                .clone()
                .expect("fit-time Option 5 should store transform"),
            *input_scale,
        ),
        other => panic!("unexpected metadata variant: {other:?}"),
    };

    let frozenspec = TermCollectionSpec {
        linear_terms: fitspec.linear_terms.clone(),
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "tps_xy".to_string(),
            basis: SmoothBasisSpec::ThinPlate {
                feature_cols: vec![0, 1],
                spec: ThinPlateBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::UserProvided(centers),
                    length_scale,
                    double_penalty: false,
                    identifiability: SpatialIdentifiability::FrozenTransform { transform: z },
                    radial_reparam: None,
                },
                input_scale: Some(input_scale),
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    let frozen_design = build_term_collection_design(data.view(), &frozenspec).unwrap();

    assert_eq!(
        fit_design.smooth.term_designs.len(),
        frozen_design.smooth.term_designs.len(),
        "frozen transform rebuild term count mismatch"
    );
    let max_abs = fit_design
        .smooth
        .term_designs
        .iter()
        .zip(frozen_design.smooth.term_designs.iter())
        .flat_map(|(a, b)| {
            let a_dense = a.to_dense();
            let b_dense = b.to_dense();
            assert_eq!(a_dense.dim(), b_dense.dim());
            a_dense
                .iter()
                .zip(b_dense.iter())
                .map(|(&x, &y)| (x - y).abs())
                .collect::<Vec<_>>()
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs <= 1e-12,
        "frozen transform rebuild mismatch max_abs={max_abs}"
    );
}

#[test]
fn frozen_spatial_replay_preserves_standardized_length_scale_compensation() {
    let n = 16usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = 0.07 * i as f64 + 0.02 * (3.0 * t).sin();
        data[[i, 1]] = 4.0 * t + 0.35 * (5.0 * t).cos();
    }

    let tps_spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "tps_xy".to_string(),
            basis: SmoothBasisSpec::ThinPlate {
                feature_cols: vec![0, 1],
                spec: ThinPlateBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 6 },
                    length_scale: 1.3,
                    double_penalty: true,
                    identifiability: SpatialIdentifiability::OrthogonalToParametric,
                    radial_reparam: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    assert_frozen_replay_matches_fit(data.view(), &tps_spec, "thin-plate");

    let matern_spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern_xy".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 6 },
                    length_scale: gam_terms::basis::MaternLengthScale::fixed(1.1),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    assert_frozen_replay_matches_fit(data.view(), &matern_spec, "matern");

    let duchon_spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "duchon_xy".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: vec![0, 1],
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 6 },
                    length_scale: Some(gam_terms::basis::MaternLengthScale::fixed(1.4)),
                    power: 5.0,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: SpatialIdentifiability::OrthogonalToParametric,
                    aniso_log_scales: None,
                    operator_penalties: DuchonOperatorPenaltySpec::default(),
                    boundary: OneDimensionalBoundary::Open,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    assert_frozen_replay_matches_fit(data.view(), &duchon_spec, "duchon");
}

#[test]
fn periodic_bspline_margin_wraps_exactly_at_period() {
    let x = array![0.0, 1.25, 2.5, 3.75, 7.0, 8.25];
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::PeriodicUniform {
            data_range: (0.0, 1.0),
            num_basis: 8,
            adaptive: false,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::None,
        boundary_conditions: Default::default(),
        boundary: OneDimensionalBoundary::Open,
    };
    let built = build_bspline_basis_1d(x.view(), &spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "periodic bspline", e));
    let dense = built.design.to_dense();
    assert_eq!(dense.ncols(), 8);
    for j in 0..dense.ncols() {
        assert!(
            (dense[[0, j]] - dense[[4, j]]).abs() < 1e-12,
            "seam row differs at column {j}: {} vs {}",
            dense[[0, j]],
            dense[[4, j]]
        );
        assert!(
            (dense[[1, j]] - dense[[5, j]]).abs() < 1e-12,
            "wrapped row differs at column {j}: {} vs {}",
            dense[[1, j]],
            dense[[5, j]]
        );
    }
    for row in dense.rows() {
        assert!((row.sum() - 1.0).abs() < 1e-12);
    }
    // gam#1561: the harmonic roughness at `penalty_order = 2` carries a DECLARED
    // structural null frame -- `cyclic_harmonic_null_frame` returns the constant
    // and the two frequency-one translates, three orthonormal columns -- and
    // `filter_penalty_candidates` now records that declaration rather than the
    // one direction the spectrum resolves through the factor's conditioning. The
    // old `1` was the measurement on a matrix the builder declared otherwise.
    assert_eq!(built.active_penalties[0].nullity, 3);
}

#[test]
fn tensor_bspline_supports_two_periodic_margins_as_torus() {
    let data = array![[0.0, 0.0], [7.0, 0.0], [0.0, 24.0], [7.0, 24.0], [1.5, 6.0]];
    let spec_day = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::PeriodicUniform {
            data_range: (0.0, 7.0),
            num_basis: 7,
            adaptive: false,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::None,
        boundary_conditions: Default::default(),
        boundary: OneDimensionalBoundary::Open,
    };
    let spec_hour = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::PeriodicUniform {
            data_range: (0.0, 24.0),
            num_basis: 8,
            adaptive: false,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::None,
        boundary_conditions: Default::default(),
        boundary: OneDimensionalBoundary::Open,
    };
    let spec_collection = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "te_day_hour".to_string(),
            basis: SmoothBasisSpec::TensorBSpline {
                feature_cols: vec![0, 1],
                spec: TensorBSplineSpec {
                    marginalspecs: vec![spec_day, spec_hour],
                    periods: Vec::new(),
                    double_penalty: false,
                    identifiability: TensorBSplineIdentifiability::None,
                    penalty_decomposition: Default::default(),
                    adaptive: false,
                },
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    let design = build_term_collection_design(data.view(), &spec_collection)
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "periodic tensor design", e));
    let dense = design.smooth.term_designs[0].to_dense();
    assert_eq!(dense.ncols(), 56);
    for j in 0..dense.ncols() {
        assert!((dense[[0, j]] - dense[[1, j]]).abs() < 1e-12);
        assert!((dense[[0, j]] - dense[[2, j]]).abs() < 1e-12);
        assert!((dense[[0, j]] - dense[[3, j]]).abs() < 1e-12);
    }
    // Each margin's roughness `∫ (∂ᵐ_d f)²` splits into its functional-ANOVA parts
    // over the other margin (#3951): the part along the other margin's penalty-null
    // functions (the constant, for a periodic margin) and the part along their
    // complement. Two margins, two parts each, and no double penalty.
    let penalties = &design.smooth.terms[0].active_penalties;
    let mut sources: Vec<(usize, Vec<usize>)> = penalties
        .iter()
        .map(|penalty| match &penalty.info.source {
            gam_terms::basis::PenaltySource::TensorMarginal { dim, range_margins } => {
                (*dim, range_margins.clone())
            }
            other => panic!("a te() without a double penalty emitted a {other:?} penalty"),
        })
        .collect();
    sources.sort();
    assert_eq!(
        sources,
        vec![(0, vec![]), (0, vec![1]), (1, vec![]), (1, vec![0])],
        "a te() of two periodic margins carries each margin's roughness split over the \
         other margin's null and range functions"
    );
    assert!(penalties.iter().all(|penalty| penalty.matrix.nrows() == 56));

    let frozen = freeze_term_collection_from_design(&spec_collection, &design)
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "freeze periodic tensor", e));
    match &frozen.smooth_terms[0].basis {
        SmoothBasisSpec::TensorBSpline { spec, .. } => {
            assert!(matches!(
                spec.marginalspecs[0].knotspec,
                BSplineKnotSpec::PeriodicUniform { data_range, .. }
                    if (data_range.1 - data_range.0 - 7.0).abs() < 1e-9
            ));
            assert!(matches!(
                spec.marginalspecs[1].knotspec,
                BSplineKnotSpec::PeriodicUniform { data_range, .. }
                    if (data_range.1 - data_range.0 - 24.0).abs() < 1e-9
            ));
        }
        _ => panic!("expected tensor spec"),
    }
}

/// Drives a two-block exact-joint κ optimization with the canonical
/// zero-work test closures (cost = total design ncols + penalty count;
/// flat gradient/Hessian; trivial EFS) and returns the resolved result.
/// Shared verbatim across the Matérn- and Duchon-freezing pins; only the
/// final `.expect` diagnostic differs, passed via `expect_msg`.
///
/// `pub(super)` so the sibling `adaptive_bounded_duchon_tests` #1601 re-home
/// (its `exact_joint_two_block_spatial_length_scale_freezes_duchon_centers` pin)
/// shares the single definition through the `drivers` parent scope.
pub(super) fn run_two_block_exact_joint_optimize(
    data: ArrayView2<'_, f64>,
    meanspec: &TermCollectionSpec,
    noisespec: &TermCollectionSpec,
    expect_msg: &str,
) -> SpatialLengthScaleOptimizationResult<f64> {
    let kappa_options = SpatialLengthScaleOptimizationOptions {
        max_outer_iter: 1,
        rel_tol: 1e-6,
        ..SpatialLengthScaleOptimizationOptions::default()
    };
    let joint_setup = two_block_exact_joint_hyper_setup(data, meanspec, noisespec);
    let theta_dim = joint_setup.theta0().len();

    let mean_terms = spatial_length_scale_term_indices(meanspec);
    let noise_terms = spatial_length_scale_term_indices(noisespec);
    let policy = gam_problem::custom_family::OuterDerivativePolicy {
        capability: gam_problem::ExactOuterDerivativeOrder::Second,
    };
    optimize_spatial_length_scale_exact_joint_typed(
        data,
        &[meanspec.clone(), noisespec.clone()],
        &[mean_terms, noise_terms],
        &kappa_options,
        &joint_setup,
        true,
        true,
        None,
        policy,
        |theta, specs, designs, _| {
            assert_eq!(theta.len(), theta_dim);
            assert_eq!(specs.len(), 2);
            Ok(designs[0].design.ncols() as f64
                + designs[1].design.ncols() as f64
                + designs[0].penalties.len() as f64
                + designs[1].penalties.len() as f64)
        },
        |theta, specs, designs, eval_mode, _| {
            assert_eq!(theta.len(), theta_dim);
            assert_eq!(specs.len(), 2);
            assert!(!designs.is_empty());
            Ok(ExactJointEvaluation {
                objective: 0.0,
                gradient: Array1::zeros(theta_dim),
                hessian: if matches!(
                    eval_mode,
                    gam_solve::estimate::reml::reml_outer_engine::EvalMode::ValueGradientHessian
                ) {
                    gam_problem::HessianValue::Dense(Array2::zeros((
                        theta_dim, theta_dim,
                    )))
                } else {
                    gam_problem::HessianValue::Unavailable
                },
                mode: (),
            })
        },
    )
    .unwrap_or_else(|e| panic!("{} failed: {:?}", expect_msg, e))
}

/// A bound far from the estimate changes nothing, so the criterion and its
/// `[ρ, ψ]` derivatives are those of the model without it, at every order. A
/// bounded fit is assembled in the transformed frame, where its ψ coordinates
/// have to be built as well.
#[test]
fn a_slack_coefficient_bound_leaves_the_joint_spatial_derivatives_unchanged() {
    use gam_problem::OuterEvalOrder;
    let n = 60usize;
    let data = Array2::from_shape_fn((n, 3), |(i, axis)| match axis {
        0 => i as f64 / (n as f64 - 1.0),
        1 => (0.618_033_988_749_894_9 * i as f64).fract(),
        _ => (0.41 * i as f64).sin(),
    });
    let eta = Array1::from_shape_fn(n, |i| {
        0.4 + (2.0 * std::f64::consts::PI * data[[i, 0]]).sin()
            + 0.5 * data[[i, 2]]
            + 0.3 * (3.7 * i as f64).sin()
    });
    let weights = Array1::ones(n);
    let offset = Array1::zeros(n);
    let evaluate = |family: &LikelihoodSpec,
                    y: &Array1<f64>,
                    coefficient_min: Option<f64>,
                    order: OuterEvalOrder| {
        let spec = TermCollectionSpec {
            linear_terms: vec![LinearTermSpec {
                name: "x3".to_string(),
                feature_cols: vec![2],
                double_penalty: false,
                coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
                coefficient_min,
                coefficient_max: None,
                frozen_function_mass: None,
            }],
            random_effect_terms: vec![],
            smooth_terms: vec![SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "matern".to_string(),
                basis: SmoothBasisSpec::Matern {
                    feature_cols: vec![0, 1],
                    spec: MaternBasisSpec {
                        periodic: None,
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
                        length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(0.6),
                        nu: MaternNu::FiveHalves,
                        include_intercept: false,
                        identifiability: MaternIdentifiability::CenterSumToZero,
                        aniso_log_scales: None,
                    },
                    input_scale: None,
                },
                shape: ShapeConstraint::None.into(),
            }],
            level: Default::default(),
        };
        let options = FitOptions {
            compute_inference: false,
            max_iter: 200,
            tol: 1e-12,
            ..FitOptions::default()
        };
        let design = build_term_collection_design(data.view(), &spec).expect("design");
        assert_eq!(design.linear_constraints.is_some(), coefficient_min.is_some());
        let frozen = freeze_term_collection_from_design(&spec, &design).expect("frozen spec");
        let spatial_terms = spatial_length_scale_term_indices(&frozen);
        let dims_per_term = spatial_dims_per_term(&frozen, &spatial_terms);
        let log_kappa = SpatialLogKappaCoords::from_length_scales_aniso(&frozen, &spatial_terms);
        let rho_dim = design.penalties.len();
        let theta: Array1<f64> = (0..rho_dim)
            .map(|j| 0.3 - 0.4 * j as f64)
            .chain(log_kappa.as_array().iter().copied())
            .collect();
        let mut evaluator = gam_solve::estimate::ExternalJointHyperEvaluator::new(
            y.view(),
            weights.view(),
            &design.design,
            offset.view(),
            &design.penalties,
            &external_opts_for_design(family, &design, &options),
            "slack bound",
        )
        .expect("evaluator");
        let mut cache = SingleBlockExactJointDesignCache::new(
            data.view(),
            frozen,
            design.clone(),
            spatial_terms,
            rho_dim,
            dims_per_term,
        )
        .expect("design cache");
        cache.ensure_theta(&theta).expect("theta applied");
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data.view(),
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .expect("hyper directions")
        .expect("one searched range");
        let (cost, gradient, hessian) = evaluate_joint_reml_outer_eval_at_theta(
            &mut evaluator,
            cache.design(),
            &theta,
            rho_dim,
            hyper_dirs,
            None,
            order,
            None,
        )
        .expect("outer evaluation");
        let hessian = hessian.materialize_dense().expect("dense Hessian");
        (cost, gradient, hessian)
    };
    let cases = [
        (LikelihoodSpec::gaussian_identity(), eta.clone()),
        (LikelihoodSpec::poisson_log(), eta.mapv(|value| value.exp().round())),
    ];
    for (family, y) in &cases {
        let free = evaluate(family, y, None, OuterEvalOrder::ValueGradientHessian);
        let free_hessian = free.2.expect("the free model has an outer Hessian");
        for order in [OuterEvalOrder::ValueAndGradient, OuterEvalOrder::ValueGradientHessian] {
            let bounded = evaluate(family, y, Some(-50.0), order);
            // Both are the same formulas in two orthogonal frames at an inner
            // tolerance of 1e-12, so they differ by rounding only.
            let mut gaps = vec![
                ("value", (bounded.0 - free.0).abs(), free.0.abs()),
                (
                    "gradient",
                    max_abs_diff_vector(&bounded.1, &free.1),
                    free.1.iter().fold(0.0, |m: f64, v| m.max(v.abs())),
                ),
            ];
            if let Some(hessian) = &bounded.2 {
                gaps.push((
                    "Hessian",
                    max_abs_diff_matrix(hessian, &free_hessian),
                    free_hessian.iter().fold(0.0, |m: f64, v| m.max(v.abs())),
                ));
            }
            for (name, gap, scale) in gaps {
                assert!(
                    gap <= 1e-7 * (1.0 + scale),
                    "{family:?} {order:?}: the slack bound moved the {name} by {gap:e} \
                     (scale {scale:e})"
                );
            }
        }
    }
}

// The eight iso-κ outer-gradient FD tests that used to live here, and the
// `iso_kappa_fd_variant_driver` behind them, were a VERBATIM fork of the
// copy in `iso_kappa_reml_gradient_fd_tests` (the module the #1521 carve
// re-homed them into) — same names, same fixtures, same assertions,
// differing only in how they spell `OuterEvalOrder`. The fork carried its
// own hard-wired finite-difference step, with a comment instructing the
// reader to keep it "in step with the live copy" by hand. #2461 is what
// that step costs, so a second unmaintained copy of it is a second copy of
// the defect; deleted rather than re-synchronised. The live module owns
// these tests and now measures every component with a self-certifying
// oracle instead of a fixed step.

/// Parity test for the unified exact-spatial joint optimizer (issue #427).
///
/// Before unification, anisotropic and isotropic spatial joint optimization
/// were two near-identical functions that differed only in diagnostic
/// labels. The shared engine `run_exact_joint_spatial_optimization` now
/// drives both, selected by `SpatialHyperKind`. For a 1-D spatial term the
/// two coordinate kinds are mathematically identical — `dims_per_term ==
/// [1]`, so each carries exactly one log-scale coordinate per term and both
/// route the same θ through `try_build_spatial_log_kappa_hyper_dirs`. The
/// converged hyperparameters and certified REML cost must therefore agree to
/// numerical round-off when the engine is invoked under either kind with
/// identical inputs. Any divergence would mean the kind discriminator leaked
/// into the numerics rather than staying confined to labels.
#[test]
fn exact_spatial_joint_engine_aniso_iso_parity_1d() {
    let n = 80usize;
    let mut data = Array2::<f64>::zeros((n, 1));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = t;
        let eta = 1.4 * (2.0 * std::f64::consts::PI * t).sin() + 0.5 * (t - 0.5);
        y[i] = eta + 0.7 * (3.7 * (i as f64) + 1.0).sin();
    }
    let weights = Array1::<f64>::ones(n);
    let offset = Array1::<f64>::zeros(n);
    let family = LikelihoodSpec::gaussian_identity();

    // 1-D Duchon term: a single log-scale axis (dims_per_term == [1]), the
    // shared geometry across both coordinate kinds.
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "parity_1d".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: vec![0],
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
                    length_scale: Some(gam_terms::basis::MaternLengthScale::auto_resolved(1.0)),
                    power: 1.0,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: SpatialIdentifiability::default(),
                    aniso_log_scales: None,
                    operator_penalties: DuchonOperatorPenaltySpec {
                        mass: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                        tension: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                        stiffness: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                    },
                    boundary: OneDimensionalBoundary::Open,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    let fit_opts = FitOptions {
        compute_inference: false,
        max_iter: 200,
        tol: 1e-12,
        ..FitOptions::default()
    };

    let design = build_term_collection_design(data.view(), &spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "design", e));
    let frozen = freeze_term_collection_from_design(&spec, &design).unwrap_or_else(|e| panic!("{} failed: {:?}", "freeze", e));
    let frozen_design = build_term_collection_design(data.view(), &frozen).unwrap_or_else(|e| panic!("{} failed: {:?}", "frozen design", e));
    let spatial_terms = spatial_length_scale_term_indices(&frozen);
    assert_eq!(spatial_terms.len(), 1, "expect a single spatial term");
    let dims_per_term = spatial_dims_per_term(&frozen, &spatial_terms);
    assert_eq!(dims_per_term, vec![1], "expect one log-scale axis");
    let rho_dim = frozen_design.penalties.len();
    assert!(rho_dim >= 1, "expect at least one penalty block");

    // Construct the joint setup exactly as the production caller does,
    // shared verbatim between the two engine invocations so that any
    // difference in the result can only come from the coordinate kind.
    let kappa_options = SpatialLengthScaleOptimizationOptions::default();
    let log_kappa0 = SpatialLogKappaCoords::from_length_scales(&frozen, &spatial_terms);
    let log_kappa_lower =
        SpatialLogKappaCoords::lower_bounds_from_data(data.view(), &frozen, &spatial_terms)
            .expect("lower isotropic-scale bounds");
    let log_kappa_upper =
        SpatialLogKappaCoords::upper_bounds_from_data(data.view(), &frozen, &spatial_terms)
            .expect("upper isotropic-scale bounds");
    let log_kappa0 = log_kappa0.clamp_to_bounds(&log_kappa_lower, &log_kappa_upper);
    let (rho_lower, rho_upper) =
        joint_rho_resolvability_domain(&frozen_design.design, &frozen_design.penalties, rho_dim);
    let setup = ExactJointHyperSetup::new(
        Array1::<f64>::zeros(rho_dim), // log λ seed (λ = 1)
        rho_lower,
        rho_upper,
        log_kappa0,
        log_kappa_lower,
        log_kappa_upper,
    );
    let theta0 = setup.theta0();
    let lower = setup.lower();
    let upper = setup.upper();

    let run = |kind: SpatialHyperKind| -> (Array1<f64>, f64) {
        run_exact_joint_spatial_optimization(
            kind,
            data.view(),
            y.view(),
            weights.view(),
            offset.view(),
            &frozen,
            &frozen_design,
            family.clone(),
            &fit_opts,
            &spatial_terms,
            &dims_per_term,
            &theta0,
            &lower,
            &upper,
            rho_dim,
            &kappa_options,
        )
        .map(|(theta_star, final_value, _seed_value, _timing)| (theta_star, final_value))
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "exact joint spatial optimization", e))
    };

    let (theta_aniso, value_aniso) = run(SpatialHyperKind::Anisotropic);
    let (theta_iso, value_iso) = run(SpatialHyperKind::Isotropic);

    assert_eq!(
        theta_aniso.len(),
        theta_iso.len(),
        "converged θ dimension must match across coordinate kinds"
    );
    // In 1-D the two kinds are numerically identical: the only difference is
    // diagnostic labels, so converged hyperparameters and the certified REML
    // cost must agree to round-off. No tolerance weakening — this is an
    // equality, not an approximation.
    for j in 0..theta_aniso.len() {
        let diff = (theta_aniso[j] - theta_iso[j]).abs();
        assert!(
            diff <= 1e-9 * (1.0 + theta_aniso[j].abs()),
            "θ[{j}] differs across kinds: aniso={:+.12e} iso={:+.12e} diff={:.3e}",
            theta_aniso[j],
            theta_iso[j],
            diff,
        );
    }
    let value_diff = (value_aniso - value_iso).abs();
    assert!(
        value_diff <= 1e-9 * (1.0 + value_aniso.abs()),
        "final REML value differs across kinds: aniso={:+.12e} iso={:+.12e} diff={:.3e}",
        value_aniso,
        value_iso,
        value_diff,
    );
    assert!(
        value_aniso.is_finite() && value_iso.is_finite(),
        "both kinds must produce a finite certified REML cost"
    );
}

// No `iso_kappa_thinplate_*_fd` companion to the Duchon FD tests above:
// thin-plate is deliberately excluded from the spatial κ-axis enrollment
// by `spatial_term_supports_hyper_optimization` (a scalar TPS κ creates
// the flat ρ/κ valleys tracked in #718 / #721 / #731 / #732), so there
// is no analytic κ-gradient on which an FD comparison could land.

#[test]
fn incremental_frozen_realizer_matches_unified_full_rebuild() {
    let n = 24usize;
    let mut data = Array2::<f64>::zeros((n, 4));
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = t;
        data[[i, 1]] = (0.35 * i as f64).sin();
        data[[i, 2]] = (i % 3) as f64;
        data[[i, 3]] = t * t;
    }

    let spec = TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: "lin".to_string(),
            feature_cols: vec![1],
            double_penalty: false,
            coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
            coefficient_min: Some(-0.5),
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: vec![RandomEffectTermSpec::of_factor("grp", 2, true)],
        smooth_terms: vec![
            SmoothTermSpec {
            frozen_parametric_residualization: None,
                name: "spatial".to_string(),
                basis: SmoothBasisSpec::Matern {
                    feature_cols: vec![0, 1],
                    spec: MaternBasisSpec {
                        periodic: None,
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 6 },
                        length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(0.8),
                        nu: MaternNu::FiveHalves,
                        include_intercept: false,
                        identifiability: MaternIdentifiability::CenterSumToZero,
                        aniso_log_scales: Some(vec![0.15, -0.15]),
                    },
                    input_scale: None,
                },
                shape: ShapeConstraint::None.into(),
            },
            SmoothTermSpec {
            frozen_parametric_residualization: None,
                name: "mono".to_string(),
                basis: SmoothBasisSpec::BSpline1D {
                    feature_col: 3,
                    spec: BSplineBasisSpec {
                        degree: 3,
                        penalty_order: 2,
                        knotspec: BSplineKnotSpec::Generate {
                            data_range: (0.0, 1.0),
                            num_internal_knots: 3,
                        },
                        double_penalty: false,
                        identifiability: BSplineIdentifiability::None,
                        boundary: OneDimensionalBoundary::Open,
                        boundary_conditions: BSplineBoundaryConditions::default(),
                    },
                },
                shape: ShapeConstraint::MonotoneIncreasing.into(),
            },
        ],
        level: Default::default(),
    };

    let base_design = build_term_collection_design(data.view(), &spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "base design", e));
    let frozen = freeze_term_collection_from_design(&spec, &base_design).unwrap_or_else(|e| panic!("{} failed: {:?}", "freeze", e));
    let spatial_terms = spatial_length_scale_term_indices(&frozen);
    assert_eq!(spatial_terms, vec![0]);

    // The joint spatial route builds its realizers from the frozen spec and the
    // COLLECTION design, which carries the collection gauge the realizer places
    // every rebuild into (#2747, #2760).
    let smooth_start = base_design.design.ncols() - base_design.smooth.total_smooth_cols();
    let fixed_before = base_design.design.clone();
    let nonspatial_range = base_design.smooth.terms[1].coeff_range.clone();
    let full_nonspatial_range =
        (smooth_start + nonspatial_range.start)..(smooth_start + nonspatial_range.end);
    let mut realizer = FrozenTermCollectionIncrementalRealizer::new(
        data.view(),
        frozen.clone(),
        base_design.clone(),
    )
    .unwrap_or_else(|e| panic!("{} failed: {:?}", "incremental realizer", e));

    let updated_log_kappa = SpatialLogKappaCoords::new_with_dims(array![0.30, -0.20], vec![2]);
    let updated_spec = updated_log_kappa
        .apply_tospec(&frozen, &spatial_terms)
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "updated spec", e));
    realizer
        .apply_log_kappa(&updated_log_kappa, &spatial_terms)
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "incremental update", e));
    let rebuilt = build_term_collection_design(data.view(), &updated_spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "rebuilt design", e));
    let reference =
        frozen_rebuild_in_collection_gauge(&rebuilt, &base_design, spatial_terms[0], "incremental realizer");

    assert_term_collection_designs_match(realizer.design(), &reference, "incremental realizer");

    let linear_range = base_design.linear_ranges[0].1.clone();
    let random_range = base_design.random_effect_ranges[0].1.clone();
    let fixed_before_dense = fixed_before.to_dense();
    let updated_full_dense = realizer.design().design.to_dense();
    let linear_diff = max_abs_diff_matrix(
        &fixed_before_dense
            .slice(s![.., linear_range.clone()])
            .to_owned(),
        &updated_full_dense.slice(s![.., linear_range]).to_owned(),
    );
    let random_diff = max_abs_diff_matrix(
        &fixed_before_dense
            .slice(s![.., random_range.clone()])
            .to_owned(),
        &updated_full_dense.slice(s![.., random_range]).to_owned(),
    );
    let nonspatial_diff = max_abs_diff_matrix(
        &fixed_before_dense
            .slice(s![.., full_nonspatial_range.clone()])
            .to_owned(),
        &updated_full_dense
            .slice(s![.., full_nonspatial_range.clone()])
            .to_owned(),
    );
    let spatial_range = base_design.smooth.terms[0].coeff_range.clone();
    let full_spatial_range =
        (smooth_start + spatial_range.start)..(smooth_start + spatial_range.end);
    let spatial_change = max_abs_diff_matrix(
        &fixed_before_dense
            .slice(s![.., full_spatial_range.clone()])
            .to_owned(),
        &updated_full_dense
            .slice(s![.., full_spatial_range])
            .to_owned(),
    );
    assert!(
        linear_diff <= 1e-12,
        "linear block changed max_abs={linear_diff}"
    );
    assert!(
        random_diff <= 1e-12,
        "random-effect block changed max_abs={random_diff}"
    );
    assert!(
        nonspatial_diff <= 1e-12,
        "unchanged smooth block changed max_abs={nonspatial_diff}"
    );
    assert!(
        spatial_change > 1e-8,
        "spatial block did not update max_abs={spatial_change}"
    );
}

#[test]
fn external_joint_evaluator_reuse_matches_fresh_state_after_theta_update() {
    let n = 26usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let x0 = i as f64 / (n as f64 - 1.0);
        let x1 = (0.21 * i as f64).sin();
        data[[i, 0]] = x0;
        data[[i, 1]] = x1;
        y[i] = (2.0 * std::f64::consts::PI * x0).sin() + 0.35 * x1;
    }

    let spec = TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: "x0".to_string(),
            feature_cols: vec![0],
            double_penalty: false,
            coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 6 },
                    length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(0.85),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    let weights = Array1::ones(n);
    let offset = Array1::zeros(n);
    let fit_opts = FitOptions {
        compute_inference: false,
        max_iter: 40,
        tol: 1e-7,
        ..FitOptions::default()
    };

    let design = build_term_collection_design(data.view(), &spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "design", e));
    let frozen = freeze_term_collection_from_design(&spec, &design).unwrap_or_else(|e| panic!("{} failed: {:?}", "freeze", e));
    let spatial_terms = spatial_length_scale_term_indices(&frozen);
    let dims_per_term = spatial_dims_per_term(&frozen, &spatial_terms);
    let rho_dim = design.penalties.len();
    let mut theta0 = Array1::<f64>::zeros(rho_dim + dims_per_term.iter().sum::<usize>());
    for j in 0..rho_dim {
        theta0[j] = 0.2 - 0.1 * j as f64;
    }
    theta0[rho_dim] = -get_spatial_length_scale(&frozen, spatial_terms[0])
        .unwrap_or_else(|| panic!("{} failed", "length scale"))
        .ln();
    let mut theta1 = theta0.clone();
    theta1[rho_dim] += 0.3;

    let external_opts =
        external_opts_for_design(&LikelihoodSpec::gaussian_identity(), &design, &fit_opts);
    let mut cache = SingleBlockExactJointDesignCache::new(
        data.view(),
        frozen,
        design.clone(),
        spatial_terms,
        rho_dim,
        dims_per_term,
    )
    .unwrap_or_else(|e| panic!("{} failed: {:?}", "single-block cache", e));
    let mut reused = gam_solve::estimate::ExternalJointHyperEvaluator::new(
        y.view(),
        weights.view(),
        &design.design,
        offset.view(),
        &design.penalties,
        &external_opts,
        "reused evaluator",
    )
    .unwrap_or_else(|e| panic!("{} failed: {:?}", "reused evaluator", e));

    let compare_eval =
        |theta: &Array1<f64>,
         cache: &mut SingleBlockExactJointDesignCache<'_>,
         reused: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>| {
            cache.ensure_theta(theta).unwrap_or_else(|e| panic!("{} failed: {:?}", "theta applied", e));

            let build_hyper_dirs = || {
                try_build_spatial_log_kappa_hyper_dirs(
                    data.view(),
                    cache.spec(),
                    cache.design(),
                    &cache.spatial_terms,
                )
                .unwrap_or_else(|e| panic!("{} failed: {:?}", "hyper dirs build", e))
                .expect("hyper dirs present")
            };

            let reused_eval = evaluate_joint_reml_outer_eval_at_theta(
                reused,
                cache.design(),
                theta,
                rho_dim,
                build_hyper_dirs(),
                None,
                gam_problem::OuterEvalOrder::ValueGradientHessian,
                None,
            )
            .expect("reused eval");

            let fresh_opts = external_opts_for_design(
                &LikelihoodSpec::gaussian_identity(),
                cache.design(),
                &fit_opts,
            );
            let mut fresh = gam_solve::estimate::ExternalJointHyperEvaluator::new(
                y.view(),
                weights.view(),
                &cache.design().design,
                offset.view(),
                &cache.design().penalties,
                &fresh_opts,
                "fresh evaluator",
            )
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "fresh evaluator", e));
            let fresh_eval = evaluate_joint_reml_outer_eval_at_theta(
                &mut fresh,
                cache.design(),
                theta,
                rho_dim,
                build_hyper_dirs(),
                None,
                gam_problem::OuterEvalOrder::ValueGradientHessian,
                None,
            )
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "fresh eval", e));

            let cost_diff = (reused_eval.0 - fresh_eval.0).abs();
            assert!(cost_diff <= 1e-10, "cost mismatch: {cost_diff}");

            let grad_diff = reused_eval
                .1
                .iter()
                .zip(fresh_eval.1.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0_f64, f64::max);
            assert!(grad_diff <= 1e-9, "gradient mismatch: {grad_diff}");

            let reused_hess = reused_eval
                .2
                .materialize_dense()
                .unwrap_or_else(|e| panic!("{} failed: {:?}", "reused hessian materializes", e))
                .expect("reused hessian present");
            let fresh_hess = fresh_eval
                .2
                .materialize_dense()
                .unwrap_or_else(|e| panic!("{} failed: {:?}", "fresh hessian materializes", e))
                .expect("fresh hessian present");
            let hess_diff = max_abs_diff_matrix(&reused_hess, &fresh_hess);
            assert!(hess_diff <= 1e-9, "hessian mismatch: {hess_diff}");

            let reused_efs = evaluate_joint_reml_efs_at_theta(
                reused,
                cache.design(),
                theta,
                rho_dim,
                build_hyper_dirs(),
                None,
                None,
            )
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "reused EFS eval", e));

            let mut fresh_efs_eval = gam_solve::estimate::ExternalJointHyperEvaluator::new(
                y.view(),
                weights.view(),
                &cache.design().design,
                offset.view(),
                &cache.design().penalties,
                &fresh_opts,
                "fresh EFS evaluator",
            )
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "fresh EFS evaluator", e));
            let fresh_efs = evaluate_joint_reml_efs_at_theta(
                &mut fresh_efs_eval,
                cache.design(),
                theta,
                rho_dim,
                build_hyper_dirs(),
                None,
                None,
            )
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "fresh EFS eval", e));

            let efs_cost_diff = (reused_efs.cost - fresh_efs.cost).abs();
            assert!(efs_cost_diff <= 1e-10, "EFS cost mismatch: {efs_cost_diff}");
            assert_eq!(reused_efs.steps.len(), fresh_efs.steps.len());
            let efs_step_diff = reused_efs
                .steps
                .iter()
                .zip(fresh_efs.steps.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0_f64, f64::max);
            assert!(efs_step_diff <= 1e-9, "EFS step mismatch: {efs_step_diff}");
        };

    compare_eval(&theta0, &mut cache, &mut reused);
    compare_eval(&theta1, &mut cache, &mut reused);
}

/// A trial length scale at which a gauged Duchon term's block lies numerically inside
/// the collection's constraint span refuses the trial, so the κ search retreats,
/// instead of failing the fit (gam#2959). The κ search of this fixture proposed
/// ψ = −18.269, where the realized block's orthogonality residual against the
/// collection's constraint block is 9.919e-1, and the untyped error ended the fit
/// (measured). The seed itself still places.
#[test]
fn a_trial_the_collection_gauge_cannot_place_refuses_instead_of_failing_2959() {
    let data = array![
        [0.0, 0.1, 0.2],
        [0.2, 0.0, 0.4],
        [0.4, 0.3, 0.1],
        [0.6, 0.5, 0.7],
        [0.8, 0.7, 0.3],
        [1.0, 0.9, 0.8],
    ];
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "duchon".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: vec![0, 1],
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 4 },
                    length_scale: Some(gam_terms::basis::MaternLengthScale::auto_resolved(0.9)),
                    power: 1.0,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: SpatialIdentifiability::default(),
                    aniso_log_scales: None,
                    operator_penalties: DuchonOperatorPenaltySpec::default(),
                    boundary: OneDimensionalBoundary::Open,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    let design = build_term_collection_design(data.view(), &spec)
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "design", e));
    let frozen = freeze_term_collection_from_design(&spec, &design)
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "freeze", e));
    let spatial_terms = spatial_length_scale_term_indices(&frozen);
    let rho_dim = design.penalties.len();
    assert!(
        design.smooth.terms[spatial_terms[0]].collection_gauge.is_some(),
        "the fixture's Duchon term is gauged, so its trials go through the placement"
    );
    let mut theta = Array1::<f64>::zeros(rho_dim + 1);
    theta[rho_dim] = -get_spatial_length_scale(&frozen, spatial_terms[0])
        .unwrap_or_else(|| panic!("{} failed", "length scale"))
        .ln();
    let cache_at = |theta: &Array1<f64>| {
        let mut cache = SingleBlockExactJointDesignCache::new(
            data.view(),
            frozen.clone(),
            design.clone(),
            spatial_terms.clone(),
            rho_dim,
            vec![1],
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "single-block cache", e));
        cache.ensure_theta(theta).map(|()| cache.design().design.ncols())
    };
    assert!(cache_at(&theta).is_ok(), "the seed ψ places in the gauge");
    // Whether this far trial is placeable moves with the realizer's conditioning
    // (it was refused at a 9.919e-1 residual, and places since the block's nullity
    // is read from its declared frame); what may not move is that it never FAILS
    // the fit: it is placed, or refused as a trial naming the placement.
    let mut beyond = theta.clone();
    beyond[rho_dim] = -18.26917481547663;
    match cache_at(&beyond) {
        Ok(_) => {}
        Err(EstimationError::TrialPointRefused { reason }) => assert!(
            reason.contains("smooth orthogonality residual too large"),
            "the refusal names the placement it could not make: {reason}"
        ),
        Err(other) => panic!("a trial the gauge cannot place must refuse the trial, got {other:?}"),
    }
    // The mapping itself, on both arms: an unplaceable block is a refused trial,
    // any other placement failure a defect.
    let unplaceable = collection_gauge_placement_error(
        "duchon",
        "psi=-18.269",
        gam_terms::basis::BasisError::CollectionGaugeNotOrthogonal {
            term: "duchon".to_string(),
            residual: 9.919e-1,
            tolerance: 1e-8,
        },
    );
    match unplaceable {
        EstimationError::TrialPointRefused { reason } => assert!(
            reason.contains("smooth orthogonality residual too large"),
            "{reason}"
        ),
        other => panic!("an unplaceable block must refuse the trial, got {other:?}"),
    }
    assert!(matches!(
        collection_gauge_placement_error(
            "duchon",
            "psi=-18.269",
            gam_terms::basis::BasisError::InvalidInput("a defect".to_string()),
        ),
        EstimationError::InvalidInput(_)
    ));
}

/// The solver takes a penalty's rank and root from its energy factor, so every block of a
/// collection has to carry the factor of its own matrix: in the first build, and again after the
/// search has moved the length scale.
#[test]
fn a_block_carries_the_factor_of_its_own_matrix_at_every_length_scale() {
    let mut rng = StdRng::seed_from_u64(1376);
    let data = Array2::<f64>::from_shape_fn((180, 2), |_| rng.random_range(-1.0..1.0));
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "surface".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 30 },
                    length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(1.0),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    };
    let factor_matches_matrix = |design: &TermCollectionDesign, at: &str| {
        for (index, block) in design.penalties.iter().enumerate() {
            let Some(gam_terms::smooth::PenaltyStructureHint::EnergyFactor { factor, .. }) =
                &block.structure_hint
            else {
                panic!("{at}: penalty {index} came without its energy factor");
            };
            let largest = |m: &Array2<f64>| m.iter().fold(0.0_f64, |top, v| top.max(v.abs()));
            let rounding = factor.nrows().max(factor.ncols()) as f64 * f64::EPSILON;
            let gap = largest(&(factor.t().dot(factor) - &block.local));
            assert!(
                gap <= rounding * largest(&block.local),
                "{at}: penalty {index} and its factor differ by {gap:e}"
            );
        }
    };
    let design = build_term_collection_design(data.view(), &spec).expect("first build");
    assert!(design.penalties.len() >= 3, "the three operator penalties of a Matérn smooth");
    factor_matches_matrix(&design, "first build");
    let ranks = gam_terms::construction::penalty_structural_ranks_at_rounding_band(
        &design.penalties.iter().map(PenaltySpec::from_blockwise_ref).collect::<Vec<_>>(),
        design.design.ncols(),
        "first build",
    )
    .expect("ranks of the first build");

    let mut realizer =
        FrozenTermCollectionIncrementalRealizer::new(data.view(), spec, design.clone())
            .expect("realizer");
    let spatial_terms = spatial_length_scale_term_indices(realizer.spec());
    for log_kappa in [-1.0, 0.5, 1.5] {
        let at = format!("log kappa {log_kappa}");
        realizer
            .apply_log_kappa(
                &SpatialLogKappaCoords::new_with_dims(array![log_kappa], vec![1]),
                &spatial_terms,
            )
            .unwrap_or_else(|error| panic!("{at}: {error:?}"));
        let moved = realizer.design();
        factor_matches_matrix(moved, &at);
        gam_terms::construction::canonicalize_penalty_specs_at_frozen_ranks(
            &moved.penalties.iter().map(PenaltySpec::from_blockwise_ref).collect::<Vec<_>>(),
            &moved.nullspace_dims,
            &ranks,
            moved.design.ncols(),
            &at,
        )
        .unwrap_or_else(|error| panic!("{at}: a rank of the first build is refused: {error}"));
    }
}
}
