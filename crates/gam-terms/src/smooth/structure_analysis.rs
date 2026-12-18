use crate::basis::{
    BSplineIdentifiability, CenterStrategy, ConstantCurvatureIdentifiability,
    MaternIdentifiability, SpatialIdentifiability,
    SphericalSplineIdentifiability,
};

use super::term_design::factor_by_level_gate;
use super::{SmoothBasisSpec, SmoothTermSpec, TensorBSplineIdentifiability};

/// Every column the smooth reads: its covariates and, in column order with
/// them, its `by=` or grouping column.
pub fn smooth_term_feature_cols(term: &SmoothTermSpec) -> Vec<usize> {
    let mut cols = term.basis.structural_feature_cols();
    let covariates = cols.len();
    let mut basis = &term.basis;
    while let SmoothBasisSpec::ByVariable { inner, by_col, .. } = basis {
        cols.push(*by_col);
        basis = inner;
    }
    if let SmoothBasisSpec::FactorSmooth { spec } = basis {
        cols.push(spec.group_col);
    }
    if cols.len() > covariates {
        cols.sort_unstable();
        cols.dedup();
    }
    cols
}

fn smooth_basis_family_rank(basis: &SmoothBasisSpec) -> u8 {
    match basis {
        SmoothBasisSpec::ByVariable { inner, .. } => smooth_basis_family_rank(inner),
        SmoothBasisSpec::BSpline1D { .. } => 0,
        SmoothBasisSpec::TensorBSpline { .. } => 1,
        SmoothBasisSpec::ThinPlate { .. } => 2,
        SmoothBasisSpec::Sphere { .. } => 3,
        SmoothBasisSpec::Matern { .. } => 4,
        SmoothBasisSpec::Duchon { .. } => 5,
        SmoothBasisSpec::Pca { .. } => 6,
        SmoothBasisSpec::ConstantCurvature { .. } => 8,
        SmoothBasisSpec::FactorSmooth { .. } => 7,
    }
}

pub(crate) fn smooth_has_frozen_identifiability(term: &SmoothTermSpec) -> bool {
    basis_has_frozen_identifiability(&term.basis)
}

fn basis_has_frozen_identifiability(basis: &SmoothBasisSpec) -> bool {
    match basis {
        SmoothBasisSpec::ByVariable { inner, .. } => basis_has_frozen_identifiability(inner),
        SmoothBasisSpec::BSpline1D { spec, .. } => {
            matches!(spec.identifiability, BSplineIdentifiability::FrozenTransform { .. })
        }
        SmoothBasisSpec::ThinPlate { spec, .. } => {
            matches!(spec.identifiability, SpatialIdentifiability::FrozenTransform { .. })
        }
        SmoothBasisSpec::Sphere { spec, .. } => {
            matches!(spec.center_strategy, CenterStrategy::UserProvided(_))
                || matches!(
                    spec.identifiability,
                    SphericalSplineIdentifiability::FrozenTransform { .. }
                )
        }
        SmoothBasisSpec::ConstantCurvature { spec, .. } => {
            matches!(spec.center_strategy, CenterStrategy::UserProvided(_))
                || matches!(
                    spec.identifiability,
                    ConstantCurvatureIdentifiability::FrozenTransform { .. }
                )
        }
        SmoothBasisSpec::Matern { spec, .. } => {
            matches!(spec.identifiability, MaternIdentifiability::FrozenTransform { .. })
        }
        SmoothBasisSpec::FactorSmooth { spec } => spec.group_frozen_levels.is_some(),
        SmoothBasisSpec::Duchon { spec, .. } => {
            matches!(spec.identifiability, SpatialIdentifiability::FrozenTransform { .. })
        }
        SmoothBasisSpec::Pca {
            centered,
            center_mean,
            ..
        } => !*centered || center_mean.is_some(),
        SmoothBasisSpec::TensorBSpline { spec, .. } => {
            matches!(spec.identifiability, TensorBSplineIdentifiability::FrozenTransform { .. })
        }
    }
}

/// Whether `target` leaves to `owner` what both can describe: it reads all columns of `owner`.
///
/// `ti()`, `bs="sz"` and random curves leave nothing to anybody, for the reasons at the three
/// questions asked here. The curve of one level of a factor `by=` is zero on all other rows, so a
/// smooth that is not for the same level does not span it: `s(x)` made `s(x, by=g)` zero (#1276).
/// What such a curve leaves to the effect of its level is up to [`factor_by_level_gate`].
fn leaves_shared_part(
    target: &SmoothTermSpec,
    target_cols: &[usize],
    owner: &SmoothTermSpec,
    owner_cols: &[usize],
) -> bool {
    let basis = &target.basis;
    if basis.is_marginally_centered_tensor()
        || basis.is_sum_to_zero_factor_smooth()
        || basis.is_random_curve()
    {
        return false;
    }
    let gate = factor_by_level_gate(target);
    if gate.is_some() && factor_by_level_gate(owner) != gate {
        return false;
    }
    owner_cols.iter().all(|column| target_cols.contains(column))
}

/// Which smooth gives up what it shares with which others, by the specs alone. The fit looks in
/// the design whether they share anything, and the advice about a formula reads the same.
pub(crate) struct SmoothStructureAnalysis {
    /// The smooths with those of fewer columns first, which keep what they share with later ones.
    pub ownership_order: Vec<usize>,
    /// For each smooth the earlier ones it leaves something to, in their order.
    pub term_owners: Vec<Vec<usize>>,
}

pub(crate) fn analyze_smooth_ownership(smoothspecs: &[SmoothTermSpec]) -> SmoothStructureAnalysis {
    let columns: Vec<Vec<usize>> = smoothspecs.iter().map(smooth_term_feature_cols).collect();
    let priority = |index: usize| {
        let (term, cols) = (&smoothspecs[index], &columns[index]);
        (cols.len(), cols, smooth_basis_family_rank(&term.basis), &term.name, index)
    };
    let mut ownership_order: Vec<usize> = (0..smoothspecs.len()).collect();
    ownership_order.sort_by(|&a, &b| priority(a).cmp(&priority(b)));

    let mut term_owners = vec![Vec::<usize>::new(); smoothspecs.len()];
    for (place, &target) in ownership_order.iter().enumerate() {
        let owns = |&owner: &usize| {
            leaves_shared_part(
                &smoothspecs[target],
                &columns[target],
                &smoothspecs[owner],
                &columns[owner],
            )
        };
        term_owners[target] = ownership_order[..place].iter().copied().filter(owns).collect();
    }
    SmoothStructureAnalysis { ownership_order, term_owners }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{BSplineBasisSpec, BSplineKnotSpec, OneDimensionalBoundary};
    use crate::smooth::{
        ByVariableSpec, FactorSmoothFlavour, FactorSmoothSpec, ShapeConstraint, TensorBSplineSpec,
    };

    fn bspline(feature_col: usize) -> SmoothBasisSpec {
        SmoothBasisSpec::BSpline1D {
            feature_col,
            spec: BSplineBasisSpec {
                degree: 3,
                penalty_order: 2,
                knotspec: BSplineKnotSpec::Generate {
                    data_range: (0.0, 1.0),
                    num_internal_knots: 5,
                },
                double_penalty: false,
                identifiability: BSplineIdentifiability::None,
                boundary: OneDimensionalBoundary::Open,
                boundary_conditions: Default::default(),
            },
        }
    }

    fn term(name: &str, basis: SmoothBasisSpec) -> SmoothTermSpec {
        SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: name.to_string(),
            basis,
            shape: ShapeConstraint::None.into(),
        }
    }

    fn level_by_term(
        name: &str,
        feature_col: usize,
        by_col: usize,
        level_bits: u64,
    ) -> SmoothTermSpec {
        term(
            name,
            SmoothBasisSpec::ByVariable {
                inner: Box::new(bspline(feature_col)),
                by_col,
                by: ByVariableSpec::Level {
                    value_bits: level_bits,
                    label: name.to_string(),
                },
            },
        )
    }

    #[test]
    fn ungated_smooth_does_not_own_factor_by_level_smooth() {
        let specs = vec![term("s(x)", bspline(0)), level_by_term("s(x):B", 0, 1, 42)];

        let analysis = analyze_smooth_ownership(&specs);

        assert_eq!(
            analysis.term_owners[1],
            Vec::<usize>::new(),
            "ungated s(x) must not own the row-gated by-factor deviation smooth"
        );
    }

    /// `ti(x, z)` and `s(g, x, bs="sz")` hold no `s(x)`, and leave nothing to one (#1470, #1605).
    #[test]
    fn smooths_without_main_effects_have_no_owner() {
        let SmoothBasisSpec::BSpline1D { spec: marginal, .. } = bspline(0) else {
            unreachable!()
        };
        let ti = SmoothBasisSpec::TensorBSpline {
            feature_cols: vec![0, 1],
            spec: TensorBSplineSpec {
                identifiability: TensorBSplineIdentifiability::MarginalSumToZero,
                ..Default::default()
            },
        };
        let sz = SmoothBasisSpec::FactorSmooth {
            spec: FactorSmoothSpec {
                feature_col: 0,
                group_col: 1,
                marginal,
                flavour: FactorSmoothFlavour::Sz,
                group_frozen_levels: None,
                adaptive: false,
            },
        };
        for basis in [ti, sz] {
            let specs = vec![term("s(x)", bspline(0)), term("rest", basis)];
            assert!(analyze_smooth_ownership(&specs).term_owners[1].is_empty());
        }
    }

    #[test]
    fn same_factor_by_level_gate_keeps_normal_subset_ownership() {
        let specs = vec![
            level_by_term("s(x):B", 0, 2, 42),
            term(
                "te(x,z):B",
                SmoothBasisSpec::ByVariable {
                    inner: Box::new(SmoothBasisSpec::TensorBSpline {
                        feature_cols: vec![0, 1],
                        spec: Default::default(),
                    }),
                    by_col: 2,
                    by: ByVariableSpec::Level {
                        value_bits: 42,
                        label: "B".to_string(),
                    },
                },
            ),
        ];

        let analysis = analyze_smooth_ownership(&specs);

        assert_eq!(
            analysis.term_owners[1],
            vec![0],
            "matching by-level gates may still use the ordinary nested smooth ownership rule"
        );
    }
}
