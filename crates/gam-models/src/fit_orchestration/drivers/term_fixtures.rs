/// Short spellings of the terms that the tests of these drivers fit.
#[cfg(test)]
mod term_fixtures {
    use super::*;
    use gam_terms::basis::{MaternBasisSpec, MaternLengthScale, MaternNu};

    /// The effect of one column, without a ridge and without bounds.
    pub(super) fn linear(name: &str, column: usize) -> LinearTermSpec {
        LinearTermSpec {
            name: name.to_string(),
            feature_cols: vec![column],
            double_penalty: false,
            coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }
    }

    pub(super) fn smooth(name: &str, basis: SmoothBasisSpec) -> SmoothTermSpec {
        SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: name.to_string(),
            basis,
            shape: ShapeConstraint::None.into(),
        }
    }

    /// A Matérn smooth of `columns` with `ν = 5/2`, whose search starts at `length`.
    pub(super) fn matern(columns: &[usize], centers: usize, length: f64) -> SmoothBasisSpec {
        SmoothBasisSpec::Matern {
            feature_cols: columns.to_vec(),
            spec: MaternBasisSpec {
                periodic: None,
                center_strategy: CenterStrategy::FarthestPoint { num_centers: centers },
                length_scale: MaternLengthScale::auto_resolved(length),
                nu: MaternNu::FiveHalves,
                include_intercept: false,
                identifiability: MaternIdentifiability::CenterSumToZero,
                aniso_log_scales: None,
            },
            input_scale: None,
        }
    }

    pub(super) fn model(
        linear_terms: Vec<LinearTermSpec>,
        smooth_terms: Vec<SmoothTermSpec>,
    ) -> TermCollectionSpec {
        TermCollectionSpec {
            linear_terms,
            random_effect_terms: vec![],
            smooth_terms,
            level: Default::default(),
        }
    }
}
