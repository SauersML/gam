//! Curvature resolution: the smallest curvature a gate may call nonzero (#2690).
//!
//! For symmetric `H` and any symmetric perturbation `δH`, Weyl's inequality bounds the
//! movement of every eigenvalue: `|σ_i(H + δH) − σ_i(H)| ≤ ‖δH‖₂`. So the resolution of an
//! eigenvalue of an analytically formed Hessian is `‖δH‖₂`, the Hessian's own error, with
//! no constant in front. It is measured, never assumed: an eigensolver's residual
//! `max_i ‖H v_i − σ_i v_i‖₂` measures the solver's error ("given this matrix, how wrong
//! is σ?"), and what remains of a Hessian identity that is exact in exact arithmetic
//! measures the assembly's ("how wrong is this matrix?").
//!
//! The error `ε_f` of a criterion's *value* is no bound here. A second difference of
//! values resolves curvature only down to `(2/√3)·√(ε_f·M₄)`, and no gate forms one.
//!
//! A gradient term `Σ_k |g_k| v_k²` in a curvature gate over `ρ = log λ` is not a
//! resolution either: `H_ρ = diag(λ)·H_λ·diag(λ) + diag(g_ρ)` makes it an exact term of the
//! chain rule.

/// A rejected attempt to state a curvature resolution.
///
/// Every variant is a refusal to manufacture a bound from an input that cannot
/// carry one, rather than a silently substituted default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CurvatureResolutionError {
    /// An analytic resolution was requested with a Hessian error that is
    /// negative or `NaN`. Zero is admissible — an exactly-formed Hessian has
    /// `‖δH‖₂ = 0` — and `+∞` is admissible, being the honest statement that
    /// no curvature on this matrix is resolvable.
    HessianError(f64),
}

impl std::fmt::Display for CurvatureResolutionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HessianError(value) => write!(
                formatter,
                "an analytic curvature resolution is Weyl's ||dH||_2 and needs a non-negative \
                 (possibly infinite) Hessian error, got {value:.6e}"
            ),
        }
    }
}

impl std::error::Error for CurvatureResolutionError {}

/// One **measured** component of `‖δH‖₂`, carrying the name of the identity
/// that measured it.
///
/// A site obtains `‖δH‖₂` by evaluating a
/// quantity that is exactly zero in exact arithmetic and reading what came
/// back. Different identities probe different parts of the error — an
/// eigensolver residual probes the *decomposition*, an invariance residual
/// probes the *assembly* — so a component without its provenance is not
/// interpretable, and this type refuses to carry one.
///
/// See [`CurvatureResolution::analytic_weyl_from_components`] for how several
/// are combined.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredHessianError {
    /// What was measured, in words a refusal message can print — e.g.
    /// `"eigensolver backward error"`.
    pub source: &'static str,
    /// The measured value, a certified lower bound on `‖δH‖₂`.
    pub value: f64,
}

impl MeasuredHessianError {
    /// A named measured component.
    pub fn new(source: &'static str, value: f64) -> Self {
        Self { source, value }
    }
}

impl std::fmt::Display for MeasuredHessianError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}={:.6e}", self.source, self.value)
    }
}

/// The smallest curvature a comparison may treat as nonzero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvatureResolution {
    resolution: f64,
    /// Which measured component set the resolution, when it came from a set of
    /// them. `None` for the single-component path.
    dominant_source: Option<&'static str>,
}

impl CurvatureResolution {
    /// The resolution at a measured `‖δH‖₂`.
    pub fn analytic_weyl(hessian_error_2norm: f64) -> Result<Self, CurvatureResolutionError> {
        if hessian_error_2norm.is_nan() || hessian_error_2norm < 0.0 {
            return Err(CurvatureResolutionError::HessianError(hessian_error_2norm));
        }
        Ok(Self {
            resolution: hessian_error_2norm,
            dominant_source: None,
        })
    }

    /// The resolution from SEVERAL measured components of `‖δH‖₂`:
    /// their **maximum**, and the component that set it is remembered.
    ///
    /// # Why the maximum, and not the sum
    ///
    /// Each component is obtained by evaluating an identity that is exactly
    /// zero in exact arithmetic, so each is a **certified lower bound** on the
    /// true `‖δH‖₂` — never an estimate of the whole of it, and never an
    /// independent additive contribution that could be summed. The largest
    /// lower bound is the strongest fact available, and using it is the
    /// least-conservative honest choice: it widens nothing beyond what one of
    /// the measurements has already demonstrated the assembly does.
    ///
    /// # Why several are needed
    ///
    /// The components answer different questions and are routinely orders
    /// apart. An eigensolver's residual answers *"given this matrix, how wrong
    /// is `σ`?"*; it says nothing whatsoever about how wrong the matrix is, and
    /// on an assembled criterion Hessian it under-reports the truth by many
    /// orders (measured: `7.4e-16` against an assembly inconsistency of
    /// `9.9e-8` on the same fixture, #2748). A site that has only the first has
    /// not measured `‖δH‖₂`; it has measured the eigensolver.
    ///
    /// Empty input is an error rather than a zero resolution: a caller with no
    /// measurement has no resolution, which is this module's standing rule.
    pub fn analytic_weyl_from_components(
        components: &[MeasuredHessianError],
    ) -> Result<Self, CurvatureResolutionError> {
        let mut dominant: Option<MeasuredHessianError> = None;
        for component in components {
            if component.value.is_nan() || component.value < 0.0 {
                return Err(CurvatureResolutionError::HessianError(component.value));
            }
            if dominant.is_none_or(|current| component.value > current.value) {
                dominant = Some(*component);
            }
        }
        let dominant = dominant.ok_or(CurvatureResolutionError::HessianError(f64::NAN))?;
        Ok(Self {
            resolution: dominant.value,
            dominant_source: Some(dominant.source),
        })
    }

    /// The resolution itself: curvatures of smaller magnitude are not
    /// distinguishable from zero by the route that produced them.
    pub fn resolution(&self) -> f64 {
        self.resolution
    }
}

impl std::fmt::Display for CurvatureResolution {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.dominant_source {
            Some(source) => write!(
                formatter,
                "{:.6e} [Weyl, ||dH||_2; set by {source}]",
                self.resolution
            ),
            None => write!(formatter, "{:.6e} [Weyl, ||dH||_2]", self.resolution),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No negative or `NaN` `‖δH‖₂`: every refusal is a refusal rather than a
    /// substituted constant.
    #[test]
    fn missing_or_impossible_measurements_are_refused_not_defaulted() {
        assert_eq!(
            CurvatureResolution::analytic_weyl(-1.0),
            Err(CurvatureResolutionError::HessianError(-1.0))
        );
        assert!(matches!(
            CurvatureResolution::analytic_weyl(f64::NAN),
            Err(CurvatureResolutionError::HessianError(_))
        ));
        assert_eq!(
            CurvatureResolution::analytic_weyl(0.0).map(|resolution| resolution.resolution()),
            Ok(0.0),
            "an exactly-formed Hessian has ||dH||_2 = 0, which is admissible"
        );
        assert_eq!(
            CurvatureResolution::analytic_weyl(f64::INFINITY)
                .map(|resolution| resolution.resolution() >= 1.0e300),
            Ok(true),
            "an infinite ||dH||_2 is the honest statement that nothing is resolvable"
        );
    }

    /// One component is exactly the single-component constructor, so a site
    /// that has only the eigensolver's measurement does not move by an ulp.
    #[test]
    fn one_component_is_bit_identical_to_the_single_measurement_law() {
        let value = 7.414_101e-16_f64;
        let from_one =
            CurvatureResolution::analytic_weyl_from_components(&[MeasuredHessianError::new(
                "eigensolver backward error",
                value,
            )])
            .expect("one non-negative component");
        let direct = CurvatureResolution::analytic_weyl(value).expect("non-negative");
        assert_eq!(
            from_one.resolution().to_bits(),
            direct.resolution().to_bits()
        );
    }

    /// A caller with no measurement has no resolution — the module's standing
    /// rule, enforced rather than defaulted to zero. A zero resolution would
    /// silently assert that the assembly is exact.
    #[test]
    fn no_measured_component_is_an_error_not_a_zero_resolution() {
        assert!(matches!(
            CurvatureResolution::analytic_weyl_from_components(&[]),
            Err(CurvatureResolutionError::HessianError(_))
        ));
    }

    /// A negative or `NaN` component is rejected wherever it sits in the list,
    /// not silently out-maxed by a larger sibling.
    #[test]
    fn a_negative_component_is_rejected_even_beside_a_larger_valid_one() {
        assert_eq!(
            CurvatureResolution::analytic_weyl_from_components(&[
                MeasuredHessianError::new("valid", 1.0e-6),
                MeasuredHessianError::new("invalid", -1.0e-9),
            ]),
            Err(CurvatureResolutionError::HessianError(-1.0e-9))
        );
        assert!(matches!(
            CurvatureResolution::analytic_weyl_from_components(&[
                MeasuredHessianError::new("valid", 1.0e-6),
                MeasuredHessianError::new("invalid", f64::NAN),
            ]),
            Err(CurvatureResolutionError::HessianError(_))
        ));
    }
}
