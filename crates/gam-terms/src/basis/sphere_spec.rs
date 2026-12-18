//! What a user can say about a smooth on the sphere. `sphere_basis` makes the basis and its
//! penalties from it.

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use super::CenterStrategy;

/// How a smooth on the sphere is built.
///
/// - `Wahba`: one kernel function for each center that `center_strategy` chooses, with the kernel
///   `wahba_kernel`.
/// - `Harmonic`: the spherical harmonics up to `max_degree`, `max_degree * (max_degree + 2)`
///   columns with the penalty `[l(l+1)]^m`. It has no centers.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SphereMethod {
    #[default]
    Wahba,
    Harmonic,
}

/// How the kernel of `SphereMethod::Wahba` is evaluated. It is that of `H^m(S²)` for
/// `m = penalty_order ∈ {1, 2, 3, 4}`,
///
/// `K_m(γ) = (1/4π) Σ_{l ≥ 1} (2l+1) · [l(l+1)]^{-m} · P_l(cos γ)`,
///
/// with the penalty `‖f‖²_{H^m} = Σ_l [l(l+1)]^m · |f̂_l|²`, which is that of
/// `SphereMethod::Harmonic` too.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SphereWahbaKernel {
    /// The default. A formula with `Li₂` and `Li₃` for `m = 2, 3` (Beatson & zu Castell 2018,
    /// "Thinplate Splines on the Sphere", SIGMA 14, 083), and 96 degrees of the series for `m = 4`.
    /// For `m = 1` the kernel is infinite where two points meet, and refused.
    #[default]
    Sobolev,
    /// Finite truncated-spectral Sobolev kernel evaluated by the Legendre
    /// 3-term recurrence:
    ///
    /// `K_L^{Sobolev}(γ) = Σ_{ℓ=1..L} c_ℓ · P_ℓ(cos γ)`,
    /// `c_0 = 0`, `c_ℓ = (2ℓ+1) / (4π · [ℓ(ℓ+1)]^m)`.
    SobolevTruncated {
        /// Largest Legendre degree retained (≥ 1). Practical range 5..200.
        lmax: u16,
    },
}

/// Intrinsic S² (sphere) smooth configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SphericalSplineBasisSpec {
    /// Center/knot selection strategy in latitude/longitude coordinates
    /// (used only when `method == Wahba`).
    pub center_strategy: CenterStrategy,
    /// The order `m ∈ {1, 2, 3, 4}` of the penalty `Σ_l [l(l+1)]^m · |f̂_l|²`. `m = 2` is the usual
    /// one on the curvature, like that of a thin plate.
    pub penalty_order: usize,
    /// Add a ridge-like shrinkage penalty.
    pub double_penalty: bool,
    /// Interpret latitude/longitude in radians instead of degrees. Default is
    /// degrees (Earth/data-frame convention); set true for radians.
    pub radians: bool,
    /// Construction method. Default Wahba (reproducing kernel); Harmonic uses
    /// real spherical harmonics with a Laplace-Beltrami eigenvalue penalty
    /// (Wood §5.6.2).
    pub method: SphereMethod,
    /// Maximum spherical-harmonic degree L when `method == Harmonic`. Basis
    /// dimension is `L * (L + 2)`. Ignored for Wahba.
    pub max_degree: Option<usize>,
    /// How the kernel of `Wahba` is evaluated.
    pub wahba_kernel: SphereWahbaKernel,
    /// What makes the columns of `Wahba` independent of the rest of the model (#532).
    ///
    /// The kernel has no constant, but on the rows its columns can come close to one, which is the
    /// intercept (#531). The model then makes them orthogonal to its parametric columns and keeps
    /// the whole transform here, so that a prediction has the columns of the fit.
    pub identifiability: SphericalSplineIdentifiability,
    /// `true` when nobody chose `max_degree`. It is then where the formula workflow starts, which
    /// refines it by the evidence of the fit. A degree or `k=` that is given stays as it is.
    pub adaptive_degree: bool,
}

/// Realized-design identifiability policy for the Wahba spherical spline (#532).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub enum SphericalSplineIdentifiability {
    /// Fit-time default: keep the raw center coefficient chart, then let the
    /// global identifiability pipeline residualize the realized design against
    /// the parametric block.
    #[default]
    CenterSumToZero,
    /// The transform of the fit, for a prediction. It has a row for each column of the raw basis,
    /// after its split into kernel and low harmonics, and a column for each coefficient of the
    /// smooth.
    FrozenTransform { transform: Array2<f64> },
}

crate::basis::frozen_chart!(SphericalSplineIdentifiability);

impl Default for SphericalSplineBasisSpec {
    fn default() -> Self {
        Self {
            center_strategy: CenterStrategy::FarthestPoint { num_centers: 50 },
            penalty_order: 2,
            double_penalty: true,
            radians: false,
            method: SphereMethod::Wahba,
            max_degree: None,
            wahba_kernel: SphereWahbaKernel::Sobolev,
            identifiability: SphericalSplineIdentifiability::CenterSumToZero,
            adaptive_degree: false,
        }
    }
}
