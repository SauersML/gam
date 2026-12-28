#[derive(Clone, Debug)]
pub struct ParametricTermSummary {
    pub name: String,
    pub estimate: f64,
    pub std_error: Option<f64>,
    /// For an unpenalized coefficient, `estimate / std_error`, referred to
    /// Student-t on the fit's Wald residual degrees of freedom when the fit's
    /// scale is estimated and to N(0, 1) when it is known
    /// (`LikelihoodScaleMetadata::wald_scale_is_estimated`). For a linear term
    /// under the REML-selected ridge, the signed square root of its recorded
    /// variance-component score statistic — the partial `t` (estimated scale)
    /// or `z` (known scale) of the unpenalized slope — since the shrunk
    /// estimate has no valid Wald reference (gam#3573).
    pub statistic: Option<f64>,
    pub pvalue: Option<f64>,
    /// Which test `statistic` and `pvalue` come from.
    pub test: ParametricTest,
    /// Why `pvalue` is absent for a ridged linear term. `None` whenever
    /// `pvalue` is present, and for every Wald-tested row.
    pub pvalue_unavailable: Option<PValueUnavailable>,
}

/// The test behind a parametric row's statistic and p-value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParametricTest {
    /// `estimate / std_error` of an unpenalized coefficient.
    Wald,
    /// The variance-component score test of a ridged linear term at `β = 0`
    /// (#3573); its statistic is not `estimate / std_error`.
    VarianceComponentScore,
}

impl ParametricTest {
    /// Serialized label carried into the model payload and the Python surface.
    pub fn label(self) -> &'static str {
        match self {
            Self::Wald => "wald",
            Self::VarianceComponentScore => "variance_component_score",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SmoothTermSummary {
    pub name: String,
    pub edf: f64,
    pub ref_df: f64,
    pub chi_sq: Option<f64>,
    pub pvalue: Option<f64>,
    pub continuous_order: Option<ContinuousSmoothnessOrder>,
    /// #2901: the label a term's `edf` carries when a penalty block it spends is not
    /// rank-bound certified ([`crate::estimate::EdfRankBound`]). That block's trace is
    /// published raw, so `edf` may lie outside `[0, dim]` and is not clamped. `None`
    /// when every block of the term is certified, or the fit recorded no bounds.
    pub edf_rank_bound: Option<String>,
    /// Where the knots of a B-spline are, if `knot_placement=` can choose it (#4666).
    pub knot_placement: Option<gam_terms::basis::RealizedKnotPlacement>,
    /// The fitted smoothing parameters of the penalty blocks this term owns, in
    /// the fit's flat layout order. Empty for an unpenalized term.
    pub lambdas: Vec<f64>,
    /// Why `pvalue` is absent, when the term or the fit leaves no valid
    /// reference law. `None` whenever `pvalue` is present.
    pub pvalue_unavailable: Option<PValueUnavailable>,
}

/// Why a term reports no significance p-value.
///
/// A reason, not a status: each variant names the property of the term, or the
/// missing piece of the fit, that leaves no valid reference distribution, so an
/// absent p-value is never confusable with a term that was never tested.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PValueUnavailable {
    /// The term is shape-constrained (`shape=` monotone, convex, concave).
    ///
    /// Its coefficients live in a cone `δ ≥ 0`, and the null `f ≡ 0` is the
    /// cone's apex, so every coordinate of the null sits on the boundary.
    /// A `χ²` or spectral reference assumes the estimate can fall on either
    /// side of the null, which it cannot. The boundary-aware references do not
    /// apply either:
    ///
    /// - The chi-bar-square law (Silvapulle & Sen 2005; Meyer 2003) is the
    ///   null law of the cone-*projected* estimate, whose face is the active
    ///   set. The term's estimate is the truncated posterior mean, which lies
    ///   strictly inside the cone and has no active set.
    /// - Conditioning on the active set is unavailable for the same reason.
    /// - Both laws hold for a fixed, unpenalized cone. Here the penalty and its
    ///   REML-selected λ shrink every face together, and the mixture weights
    ///   move with them.
    ShapeConstrained,
    /// The fit carries no exact penalized Hessian `H` and weighted Gram
    /// `X'WX` in one coefficient layout (its inference block was not kept), or
    /// they are not one finite fit. The score and its covariance are read off
    /// exactly those two, and a Gram reconstructed without the fitted weights
    /// would give a reference law for a different statistic.
    FitCurvatureUnavailable,
    /// The fit's coefficient covariance scale (the dispersion `φ` the score
    /// is standardized by) cannot be resolved from its likelihood metadata.
    DispersionUnavailable,
    /// The term is not identified apart from the rest of the model: the other
    /// coefficients' penalized Hessian is not positive definite, the term's
    /// score has no variance left once they are fitted, or a constraint that the
    /// fit binds holds one of its coefficients.
    NotIdentified,
    /// The fit's likelihood curvature `H − S(λ)` is indefinite on the term's
    /// score once the other coefficients are fitted. A custom family's
    /// penalized Hessian is its observed information, which need not be
    /// positive semidefinite at a penalized mode; the score then has no
    /// covariance to refer it to.
    IndefiniteCurvature,
    /// The scale is estimated, but the fit records no working model, or the
    /// full model fit unpenalized leaves no residual (`n⁺ ≤ rank(X'WX)`) for
    /// the denominator `D′/ν` of the reference law (gam#3832).
    ResidualDfUnavailable,
}

impl From<gam_terms::inference::smooth_score_test::SmoothScoreTestRefusal>
    for PValueUnavailable
{
    /// The score test's own refusal, named on the summary surface. One mapping
    /// for every caller of the kernel, so the scalar and multinomial tables
    /// cannot report the same refusal under different names.
    fn from(refusal: gam_terms::inference::smooth_score_test::SmoothScoreTestRefusal) -> Self {
        use gam_terms::inference::smooth_score_test::SmoothScoreTestRefusal as Refusal;
        match refusal {
            Refusal::InconsistentFit => Self::FitCurvatureUnavailable,
            Refusal::NotIdentified => Self::NotIdentified,
            Refusal::IndefiniteCurvature => Self::IndefiniteCurvature,
            Refusal::ResidualDfUnavailable => Self::ResidualDfUnavailable,
        }
    }
}

impl PValueUnavailable {
    /// Serialized label carried into the model payload and the Python surface.
    pub fn label(self) -> &'static str {
        match self {
            Self::ShapeConstrained => "shape_constrained",
            Self::FitCurvatureUnavailable => "fit_curvature_unavailable",
            Self::DispersionUnavailable => "dispersion_unavailable",
            Self::NotIdentified => "not_identified",
            Self::IndefiniteCurvature => "indefinite_curvature",
            Self::ResidualDfUnavailable => "residual_df_unavailable",
        }
    }

    /// One-line explanation printed beside the summary table.
    pub fn explanation(self) -> &'static str {
        match self {
            Self::ShapeConstrained => {
                "shape-constrained: the null f = 0 is the apex of the constraint cone, so no \
                 chi-square, spectral or chi-bar-square reference is valid for the truncated \
                 posterior mean; no p-value is reported"
            }
            Self::FitCurvatureUnavailable => {
                "fit curvature unavailable: the fit kept no exact penalized Hessian and weighted \
                 Gram, which the score test is read off; no p-value is reported"
            }
            Self::DispersionUnavailable => {
                "dispersion unavailable: the fit's coefficient covariance scale cannot be \
                 resolved from its likelihood metadata; no p-value is reported"
            }
            Self::NotIdentified => {
                "not identified: the term's score has no variance once the other terms are \
                 fitted; no p-value is reported"
            }
            Self::IndefiniteCurvature => {
                "indefinite curvature: the fit's likelihood curvature leaves the term's score an \
                 indefinite covariance, so the score has no variance law; no p-value is reported"
            }
            Self::ResidualDfUnavailable => {
                "residual df unavailable: the scale is estimated but the full model fit \
                 unpenalized leaves no residual to estimate it from (or the fit recorded no \
                 working model); no p-value is reported"
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContinuousSmoothnessOrderStatus {
    /// `R ≥ 4`: the penalties are those of a Matérn field.
    Ok,
    /// `R < 4`: the spectral polynomial has no real factors. Above 2, `ν` and `κ²` are given all
    /// the same.
    NonMaternRegime,
    /// No stiffness: `ν = 1` and `κ² = λ₀/λ₁`.
    FirstOrderLimit,
    /// No mass: `ν = 1` and `κ² = 0`.
    IntrinsicLimit,
    /// The strengths or their scales define no order.
    UndefinedZeroLambda,
}

#[derive(Clone, Debug)]
pub struct ContinuousSmoothnessOrder {
    pub lambda0: f64,
    pub lambda1: f64,
    pub lambda2: f64,
    pub r_ratio: Option<f64>,
    pub nu: Option<f64>,
    pub kappa2: Option<f64>,
    pub status: ContinuousSmoothnessOrderStatus,
}

/// The smoothness order that the strengths of a term's three operator penalties stand for: the mass
/// `∫f²`, the tension `∫|∇f|²` and the stiffness `∫(Δf)²`, in this order.
///
/// The fit searches strengths `λ̃_k` of the normalized penalties `S_k/c_k`, so the `S_k` themselves
/// have `λ_k = λ̃_k/c_k`. They are read as proportional to the first three terms
/// `a_m = C(ν, m)·κ^{2(ν−m)}` of `(κ² + |ω|²)^ν`, whose ratios give
///
/// ```text
/// R = λ₁²/(λ₀λ₂) = 2ν/(ν−1),   ν = R/(R−2),   κ² = (ν−1)/2 · λ₁/λ₂ = λ₁/((R−2)·λ₂)
/// ```
///
/// with a finite `ν > 1` where `R > 2`. The discriminant of `λ₀ + λ₁x + λ₂x²` is `λ₀λ₂(R − 4)`: a
/// perfect square `(κ² + x)²` at `R = 4`, and no real factors below it. A small positive mass or
/// stiffness is no special case, because these forms reach the limits without them continuously.
pub(crate) fn compute_continuous_smoothness_order(
    lambda_tilde: [f64; 3],
    normalization_scale: [f64; 3],
) -> ContinuousSmoothnessOrder {
    use ContinuousSmoothnessOrderStatus as Status;
    let lambda: [f64; 3] = std::array::from_fn(|k| lambda_tilde[k] / normalization_scale[k]);
    let [lambda0, lambda1, lambda2] = lambda;
    let order = |r_ratio: Option<f64>, matern: Option<[f64; 2]>, status: Status| {
        ContinuousSmoothnessOrder {
            lambda0,
            lambda1,
            lambda2,
            r_ratio,
            nu: matern.map(|[nu, _]| nu),
            kappa2: matern.map(|[_, kappa2]| kappa2),
            status,
        }
    };
    if !lambda.iter().all(|value| value.is_finite()) {
        return order(None, None, Status::UndefinedZeroLambda);
    }
    match lambda.map(|value| value > 0.0) {
        [true, _, true] => {}
        [false, true, true] => return order(None, Some([1.0, 0.0]), Status::IntrinsicLimit),
        [true, true, false] => {
            return order(None, Some([1.0, lambda0 / lambda1]), Status::FirstOrderLimit);
        }
        _ => return order(None, None, Status::UndefinedZeroLambda),
    }
    let r_ratio = (lambda1 * lambda1) / (lambda0 * lambda2);
    if !r_ratio.is_finite() {
        return order(None, None, Status::UndefinedZeroLambda);
    }
    // The discriminant is two rounded products and a subtraction. Inside their rounding band it is
    // zero to the resolution the arithmetic has, which is the perfect square.
    let discriminant = lambda1 * lambda1 - 4.0 * lambda0 * lambda2;
    let discriminant_band =
        gam_linalg::roundoff::accumulation_band(2, lambda1 * lambda1 + 4.0 * lambda0 * lambda2);
    let status =
        if discriminant < -discriminant_band { Status::NonMaternRegime } else { Status::Ok };
    // `R` is two rounded products and a quotient; where `R − 2` lies inside its rounding band,
    // `ν` has no correct digit.
    if r_ratio - 2.0 <= gam_linalg::roundoff::accumulation_growth(3) * r_ratio {
        return order(Some(r_ratio), None, status);
    }
    let matern = [r_ratio / (r_ratio - 2.0), lambda1 / ((r_ratio - 2.0) * lambda2)];
    if !matern.iter().all(|value| value.is_finite()) {
        return order(Some(r_ratio), None, Status::UndefinedZeroLambda);
    }
    order(Some(r_ratio), Some(matern), status)
}

#[cfg(test)]
mod pvalue_unavailable_tests {
    use super::*;
    use crate::estimate::smooth_pvalue_unavailable;
    use gam_terms::smooth::{ShapeConstraint, ShapeSet, ShapeSpec};

    /// Every shape request (atom, conjunction, per-margin tensor) withholds
    /// the p-value with the typed reason, and only the unconstrained smooth is
    /// testable.
    #[test]
    fn every_shape_constraint_withholds_the_smooth_pvalue() {
        assert_eq!(smooth_pvalue_unavailable(&ShapeSpec::None), None);
        let mut conjunction = ShapeSet::single(ShapeConstraint::MonotoneIncreasing);
        conjunction
            .insert(ShapeConstraint::Concave)
            .expect("increasing and concave are compatible");
        let per_margin = ShapeSpec::PerMargin(vec![
            ShapeSet::single(ShapeConstraint::MonotoneIncreasing),
            ShapeSet::default(),
        ]);
        for shape in [
            ShapeConstraint::MonotoneIncreasing.into(),
            ShapeConstraint::MonotoneDecreasing.into(),
            ShapeConstraint::Convex.into(),
            ShapeConstraint::Concave.into(),
            ShapeSpec::Joint(conjunction),
            per_margin,
        ] {
            assert_eq!(
                smooth_pvalue_unavailable(&shape),
                Some(PValueUnavailable::ShapeConstrained),
                "{shape:?}"
            );
        }
        assert_eq!(
            PValueUnavailable::ShapeConstrained.label(),
            "shape_constrained"
        );
    }
}
