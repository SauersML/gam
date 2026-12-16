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
    pub pvalue_unavailable: Option<ParametricPValueUnavailable>,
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

/// Why a ridged linear term reports no p-value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParametricPValueUnavailable {
    /// The variance-component score test could not be computed, with the
    /// test's own reason.
    VarianceComponent(gam_terms::inference::random_effect_test::RandomEffectTestUnavailable),
    /// The fit carries no score-test record for this ridged term: a model
    /// saved before the test existed, or a fit route that does not compute it.
    VarianceComponentTestNotRecorded,
}

impl ParametricPValueUnavailable {
    /// Serialized label carried into the model payload and the Python surface.
    pub fn label(self) -> &'static str {
        match self {
            Self::VarianceComponent(reason) => reason.label(),
            Self::VarianceComponentTestNotRecorded => "linear_term_test_not_recorded",
        }
    }

    /// One-line explanation printed beside the summary table.
    pub fn explanation(self) -> &'static str {
        match self {
            Self::VarianceComponent(reason) => reason.explanation(),
            Self::VarianceComponentTestNotRecorded => {
                "the fit carries no variance-component score test for this ridged linear term"
            }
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
    /// Issue #340: human-readable note describing an automatic B-spline
    /// basis-shrink performed at fit time when `n` was too small for the
    /// user's requested `(degree, num_internal_knots)`. `None` means no
    /// shrink occurred (or the term is not a B-spline 1D smooth).
    pub basis_note: Option<String>,
    /// #2901: the label a term's `edf` carries when a penalty block it spends is not
    /// rank-bound certified ([`crate::estimate::EdfRankBound`]). That block's trace is
    /// published raw, so `edf` may lie outside `[0, dim]` and is not clamped. `None`
    /// when every block of the term is certified, or the fit recorded no bounds.
    pub edf_rank_bound: Option<String>,
    /// The fitted smoothing parameters of the penalty blocks this term owns, in
    /// the fit's flat layout order. Empty for an unpenalized term.
    pub lambdas: Vec<f64>,
    /// Why `pvalue` is absent, when the term or the fit leaves no valid
    /// reference law. `None` whenever `pvalue` is present.
    pub pvalue_unavailable: Option<SmoothPValueUnavailable>,
}

/// Why a smooth term reports no significance p-value.
///
/// A reason, not a status: each variant names the property of the term, or the
/// missing piece of the fit, that leaves no valid reference distribution, so an
/// absent p-value is never confusable with a term that was never tested.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmoothPValueUnavailable {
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
    ///   set. The term's estimate is a posterior mean over such projections,
    ///   which mixes the faces and has no single active set.
    /// - Conditioning on the active set is unavailable for the same reason.
    /// - Both laws hold for a fixed, unpenalized cone. Here the penalty and its
    ///   REML-selected λ shrink every face together, and the mixture weights
    ///   move with them.
    ShapeConstrained,
    /// The term has coefficient directions that none of its penalties shrink.
    ///
    /// The score test treats the smooth as the variance components
    /// `β_j ~ N(0, Σ_l τ_l·S_l⁺)`, one per penalty, and tests `τ = 0`. A direction outside every
    /// penalty's range is a fixed effect of the term, which `τ = 0` does not
    /// remove, so "no effect" is not the variance-component null and the
    /// score's reference law does not describe it.
    UnpenalizedDirection,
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
    /// coefficients' penalized Hessian is not positive definite, or the term's
    /// score has no variance left once they are fitted.
    NotIdentified,
    /// The fit's likelihood curvature `H − S(λ)` is indefinite on the term's
    /// score once the other coefficients are fitted. A custom family's
    /// penalized Hessian is its observed information, which need not be
    /// positive semidefinite at a penalized mode; the score then has no
    /// covariance to refer it to.
    IndefiniteCurvature,
    /// The scale is estimated, but the fit records no working residual, or the
    /// full model fit unpenalized leaves no residual (`n⁺ ≤ rank(X'WX)`) for
    /// the denominator `D′/ν` of the reference law (gam#3832).
    ResidualDfUnavailable,
    /// A random-effect term whose variance-component score test
    /// (`gam_terms::inference::random_effect_test`) could not be computed, with
    /// the test's own reason.
    RandomEffect(gam_terms::inference::random_effect_test::RandomEffectTestUnavailable),
    /// A random-effect term the fit carries no test record for: a model saved
    /// before the test existed, or a fit route that does not compute it.
    RandomEffectTestNotRecorded,
}

impl From<gam_terms::inference::smooth_score_test::SmoothScoreTestRefusal>
    for SmoothPValueUnavailable
{
    /// The score test's own refusal, named on the summary surface. One mapping
    /// for every caller of the kernel, so the scalar and multinomial tables
    /// cannot report the same refusal under different names.
    fn from(refusal: gam_terms::inference::smooth_score_test::SmoothScoreTestRefusal) -> Self {
        use gam_terms::inference::smooth_score_test::SmoothScoreTestRefusal as Refusal;
        match refusal {
            Refusal::InconsistentFit => Self::FitCurvatureUnavailable,
            Refusal::UnpenalizedDirection => Self::UnpenalizedDirection,
            Refusal::NotIdentified => Self::NotIdentified,
            Refusal::IndefiniteCurvature => Self::IndefiniteCurvature,
            Refusal::ResidualDfUnavailable => Self::ResidualDfUnavailable,
        }
    }
}

impl SmoothPValueUnavailable {
    /// Serialized label carried into the model payload and the Python surface.
    pub fn label(self) -> &'static str {
        match self {
            Self::ShapeConstrained => "shape_constrained",
            Self::UnpenalizedDirection => "unpenalized_direction",
            Self::FitCurvatureUnavailable => "fit_curvature_unavailable",
            Self::DispersionUnavailable => "dispersion_unavailable",
            Self::NotIdentified => "not_identified",
            Self::IndefiniteCurvature => "indefinite_curvature",
            Self::ResidualDfUnavailable => "residual_df_unavailable",
            Self::RandomEffect(reason) => reason.label(),
            Self::RandomEffectTestNotRecorded => "random_effect_test_not_recorded",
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
            Self::UnpenalizedDirection => {
                "unpenalized direction: some coefficient direction of the term is shrunk by no \
                 penalty, so f = 0 is not the variance-component null tau = 0; no p-value is \
                 reported"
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
                 working residual); no p-value is reported"
            }
            Self::RandomEffect(reason) => reason.explanation(),
            Self::RandomEffectTestNotRecorded => {
                "the fit carries no variance-component test for this random effect"
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContinuousSmoothnessOrderStatus {
    Ok,
    NonMaternRegime,
    FirstOrderLimit,
    IntrinsicLimit,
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

/// Convert optimizer-scale lambdas into physical lambdas for raw operator penalties.
///
/// Derivation:
///   We optimize with normalized penalties
///     sum_k lambda_tilde_k * S_tilde_k
///   where
///     S_tilde_k = (1 / c_k) * S_k.
///
///   Define physical lambdas by requiring operator equality:
///     sum_k lambda_k * S_k  ==  sum_k lambda_tilde_k * S_tilde_k
///                           ==  sum_k lambda_tilde_k * (1/c_k) * S_k
///                           ==  sum_k (lambda_tilde_k / c_k) * S_k.
///
///   Therefore, coefficient matching gives:
///     lambda_k = lambda_tilde_k / c_k.
///
/// This helper performs exactly that mapping and validates positivity/finite values.
fn unscale_to_physical_lambdas(
    lambda_tilde: [f64; 3],
    normalization_scale: [f64; 3],
) -> Option<[f64; 3]> {
    let mut out = [f64::NAN; 3];
    for k in 0..3 {
        let c = normalization_scale[k];
        if !(c.is_finite() && c > 0.0) {
            return None;
        }
        out[k] = lambda_tilde[k] / c;
    }
    Some(out)
}

// Continuous smoothness/order diagnostic from three operator penalties.
//
// Full derivation and implementation contract
// We assume one smooth term has exactly three operator penalties in term-local order:
//   S0 = mass, S1 = tension (|grad f|^2), S2 = stiffness ((Delta f)^2).
//
// 1) Unscaling (physical lambda from optimizer lambda)
// If penalties were normalized before optimization:
//   S_tilde_k = S_k / c_k
// and the optimizer fits lambda_tilde_k, then
//   lambda_tilde_k * (beta-mu)' S_tilde_k (beta-mu)
// = lambda_tilde_k * (beta-mu)' (S_k / c_k) (beta-mu)
// = (lambda_tilde_k / c_k) * (beta-mu)' S_k (beta-mu).
//
// Therefore physical lambdas are:
//   lambda_k = lambda_tilde_k / c_k,  k in {0,1,2}.
//
// 2) SPDE/binomial coefficient mapping
// If the fitted (lambda0,lambda1,lambda2) are interpreted as proportional to
//   a_m(kappa,nu) = C(nu,m) * kappa^(2*(nu-m)),  m=0,1,2,
// then
//   a0 = kappa^(2*nu)
//   a1 = nu * kappa^(2*nu-2)
//   a2 = nu*(nu-1)/2 * kappa^(2*nu-4)
//
// Ratios:
//   lambda0/lambda2 = a0/a2 = 2*kappa^4 / (nu*(nu-1))
//   lambda1/lambda2 = a1/a2 = 2*kappa^2 / (nu-1)
//
// Define:
//   R = lambda1^2 / (lambda0*lambda2).
// Then
//   R = a1^2/(a0*a2) = 2*nu/(nu-1).
// Solve for nu:
//   nu = R/(R-2), requiring R>2 for finite nu>1.
//
// And from lambda1/lambda2:
//   kappa^2 = ((nu-1)/2) * (lambda1/lambda2)
//           = lambda1 / ((R-2)*lambda2).
//
// 3) Boundary/discriminant interpretation
// Spectral polynomial in x=|omega|^2:
//   Q(x) = lambda0 + lambda1*x + lambda2*x^2.
//
// Perfect-square Matérn(2) form is:
//   Q(x) proportional to (kappa^2 + x)^2
// which implies:
//   lambda1^2 = 4*lambda0*lambda2  <=>  R = 4.
//
// Discriminant:
//   D = lambda1^2 - 4*lambda0*lambda2 = lambda0*lambda2*(R-4).
// Hence:
//   R < 4  => D < 0 => no real factorization into two real range terms
//            => flagged as NonMaternRegime.
//   R = 4  => exact boundary (perfect square) => treated as Matérn-compatible.
//
// 4) Degenerate limits and guards
// - If lambda0 or lambda2 is zero (or negative), the 3-term inversion would
//   divide by it: report the limit below when the remaining lambdas define one,
//   and UndefinedZeroLambda otherwise, without dividing by those terms.
// - Intrinsic limit (lambda0 = 0, with positive lambda1/lambda2):
//     R = lambda1^2/(lambda0*lambda2) -> +inf
//     nu = R/(R-2) -> 1+
//     kappa^2 = lambda1/((R-2)lambda2) -> 0+.
//   We expose this explicitly as IntrinsicLimit with nu=1 and kappa^2=0. A small
//   positive lambda0 is not a special case: the closed forms below approach the
//   same limit continuously.
// - If R - 2 lies inside R's own rounding band (R <= 2 included), nu = R/(R-2)
//   is undefined or has no correct digit; keep nu/kappa2 unset.
//
// Status policy in this implementation:
// - Ok:                R >= 4 and valid finite nu/kappa2.
// - NonMaternRegime:   R < 4; if additionally R > 2, we still report effective
//                      nu/kappa2 as diagnostics, but mark non-Matérn status.
// - IntrinsicLimit:    lambda0 is zero; report nu=1, kappa^2=0.
// - UndefinedZeroLambda: invalid scaling/lambda inputs or unstable inversion.
pub(crate) fn compute_continuous_smoothness_order(
    lambda_tilde: [f64; 3],
    normalization_scale: [f64; 3],
) -> ContinuousSmoothnessOrder {
    let Some(lambda) = unscale_to_physical_lambdas(lambda_tilde, normalization_scale) else {
        return ContinuousSmoothnessOrder {
            lambda0: f64::NAN,
            lambda1: f64::NAN,
            lambda2: f64::NAN,
            r_ratio: None,
            nu: None,
            kappa2: None,
            status: ContinuousSmoothnessOrderStatus::UndefinedZeroLambda,
        };
    };
    let [lambda0, lambda1, lambda2] = lambda;
    if !lambda0.is_finite() || !lambda1.is_finite() || !lambda2.is_finite() {
        return ContinuousSmoothnessOrder {
            lambda0,
            lambda1,
            lambda2,
            r_ratio: None,
            nu: None,
            kappa2: None,
            status: ContinuousSmoothnessOrderStatus::UndefinedZeroLambda,
        };
    }

    // Intrinsic limit: mass term vanishes (kappa^2 = 0).
    if lambda0 <= 0.0 {
        if lambda1 > 0.0 && lambda2 > 0.0 {
            return ContinuousSmoothnessOrder {
                lambda0,
                lambda1,
                lambda2,
                r_ratio: None,
                nu: Some(1.0),
                kappa2: Some(0.0),
                status: ContinuousSmoothnessOrderStatus::IntrinsicLimit,
            };
        }
        return ContinuousSmoothnessOrder {
            lambda0,
            lambda1,
            lambda2,
            r_ratio: None,
            nu: None,
            kappa2: None,
            status: ContinuousSmoothnessOrderStatus::UndefinedZeroLambda,
        };
    }
    // First-order limit when stiffness vanishes:
    //   lambda2 = 0 => use lambda0/lambda1 = kappa^2 with nu = 1.
    if lambda2 <= 0.0 {
        if lambda1 > 0.0 {
            return ContinuousSmoothnessOrder {
                lambda0,
                lambda1,
                lambda2,
                r_ratio: None,
                nu: Some(1.0),
                kappa2: Some(lambda0 / lambda1),
                status: ContinuousSmoothnessOrderStatus::FirstOrderLimit,
            };
        }
        return ContinuousSmoothnessOrder {
            lambda0,
            lambda1,
            lambda2,
            r_ratio: None,
            nu: None,
            kappa2: None,
            status: ContinuousSmoothnessOrderStatus::UndefinedZeroLambda,
        };
    }

    let r_ratio = (lambda1 * lambda1) / (lambda0 * lambda2);
    if !r_ratio.is_finite() {
        return ContinuousSmoothnessOrder {
            lambda0,
            lambda1,
            lambda2,
            r_ratio: None,
            nu: None,
            kappa2: None,
            status: ContinuousSmoothnessOrderStatus::UndefinedZeroLambda,
        };
    }

    // From a_m = binom(nu,m) * kappa^{2(nu-m)} with m=0,1,2:
    //   R = lambda1^2 / (lambda0*lambda2) = 2*nu/(nu-1)
    //   nu = R/(R-2), and kappa^2 = lambda1 / ((R-2)*lambda2).
    //
    // Discriminant of spectral quadratic P(t)=lambda0+lambda1*t+lambda2*t^2:
    //   Delta_P = lambda1^2 - 4*lambda0*lambda2 = lambda0*lambda2*(R-4).
    // Non-Matérn regime is flagged by Delta_P < 0 (equiv. R < 4),
    // but nu/kappa2 are still reported when R > 2 as effective diagnostics.
    //
    // Delta_P is two rounded products and a subtraction: a value inside that
    // inner product's rounding band gamma_2*(lambda1^2 + 4*lambda0*lambda2) is the
    // perfect-square boundary R = 4 to the resolution the arithmetic has.
    let discriminant = lambda1 * lambda1 - 4.0 * lambda0 * lambda2;
    let discriminant_band =
        gam_linalg::roundoff::accumulation_band(2, lambda1 * lambda1 + 4.0 * lambda0 * lambda2);
    let status = if discriminant < -discriminant_band {
        ContinuousSmoothnessOrderStatus::NonMaternRegime
    } else {
        // Includes exact boundary R=4 (perfect-square case) and numerically
        // indistinguishable near-boundary points.
        ContinuousSmoothnessOrderStatus::Ok
    };
    // R is two rounded products and a quotient; when R - 2 sits inside R's own
    // rounding band gamma_3*R, nu = R/(R-2) has no correct digit.
    if r_ratio - 2.0 <= gam_linalg::roundoff::accumulation_growth(3) * r_ratio {
        return ContinuousSmoothnessOrder {
            lambda0,
            lambda1,
            lambda2,
            r_ratio: Some(r_ratio),
            nu: None,
            kappa2: None,
            status,
        };
    }
    let nu = r_ratio / (r_ratio - 2.0);
    // Closed-form extraction required by the continuous-order benchmark:
    //
    //   R = lambda1^2 / (lambda0*lambda2) = 2*nu/(nu-1)
    //   => nu = R/(R-2).
    //
    //   lambda1/lambda2 = 2*kappa^2/(nu-1)
    //   => kappa^2 = ((nu-1)/2)*(lambda1/lambda2)
    //             = lambda1 / ((R-2)*lambda2).
    //
    // We use this exact closed form as the reported kappa^2.
    let kappa2 = lambda1 / ((r_ratio - 2.0) * lambda2);
    if !nu.is_finite() || !kappa2.is_finite() {
        return ContinuousSmoothnessOrder {
            lambda0,
            lambda1,
            lambda2,
            r_ratio: Some(r_ratio),
            nu: None,
            kappa2: None,
            status: ContinuousSmoothnessOrderStatus::UndefinedZeroLambda,
        };
    }

    ContinuousSmoothnessOrder {
        lambda0,
        lambda1,
        lambda2,
        r_ratio: Some(r_ratio),
        nu: Some(nu),
        kappa2: Some(kappa2),
        status,
    }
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
                Some(SmoothPValueUnavailable::ShapeConstrained),
                "{shape:?}"
            );
        }
        assert_eq!(
            SmoothPValueUnavailable::ShapeConstrained.label(),
            "shape_constrained"
        );
    }
}
