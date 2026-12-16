use std::fmt;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

#[derive(Debug, Clone, PartialEq)]
pub enum GeometryError {
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        got: usize,
    },
    InvalidPoint(&'static str),
    Singular(&'static str),
    /// A manifold primitive has no implementation for this manifold and must
    /// not silently fall back to a wrong default (e.g. a curved-manifold VJP
    /// for which no closed form is wired up yet).
    Unsupported(&'static str),
    /// An iterative geometry primitive exhausted or stalled without satisfying
    /// its analytic first-order certificate. The evidence is carried in the
    /// error so callers can distinguish non-convergence from invalid geometry
    /// and inspect the achieved residual rather than receiving a partial point.
    NonConvergence {
        context: &'static str,
        iterations: usize,
        residual: f64,
        tolerance: f64,
    },
    /// A Karcher solve reached first-order stationarity on a positively curved
    /// manifold, but the weighted support does not fit inside the analytic
    /// strongly-convex ball that certifies this stationary point as the unique
    /// global Fréchet mean. Returning the local basin would make the chart
    /// origin depend on initialization; callers must instead provide an
    /// explicit base point or better-localized data.
    FrechetMeanNotGloballyCertified {
        context: &'static str,
        stationarity_residual: f64,
        tolerance: f64,
        support_radius: f64,
        uniqueness_radius: f64,
    },
    /// The weighted support of a Fréchet mean on a positively curved manifold
    /// spreads from its seed, a positive-mass sample, by at least twice the
    /// global-uniqueness radius. A mean certified by that radius would lie
    /// within it of every positive-mass sample, the seed included, so by the
    /// triangle inequality no stationary point can be certified and the Karcher
    /// descent is not run. Callers must provide an explicit base point or
    /// better-localized data.
    FrechetMeanSupportNotLocalized {
        context: &'static str,
        seed_spread: f64,
        uniqueness_radius: f64,
    },
    /// A point that must lie on the unit sphere is off it by more than an f64
    /// normalization can leave it: `squared_norm_defect = |‖p‖² − 1|` exceeds
    /// [`unit_normalization_band`](gam_math::roundoff::unit_normalization_band).
    /// Iterates stay inside that band by construction (the sphere exponential
    /// normalizes its output), so this names an input that was never normalized
    /// in f64, or not normalized at all. It is refused rather than normalized
    /// silently, so a wrong vector passed as a point is caught where it enters.
    PointOffUnitSphere {
        context: &'static str,
        squared_norm_defect: f64,
        band: f64,
    },
}

impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                context,
                expected,
                got,
            } => write!(f, "{context} expected length {expected}, got {got}"),
            Self::InvalidPoint(message) => write!(f, "invalid manifold point: {message}"),
            Self::Singular(message) => write!(f, "singular geometry operation: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported geometry operation: {message}"),
            Self::NonConvergence {
                context,
                iterations,
                residual,
                tolerance,
            } => write!(
                f,
                "{context} did not converge after {iterations} iterations: \
                 stationarity residual {residual:.6e} exceeds tolerance {tolerance:.6e}"
            ),
            Self::FrechetMeanNotGloballyCertified {
                context,
                stationarity_residual,
                tolerance,
                support_radius,
                uniqueness_radius,
            } => write!(
                f,
                "{context} reached stationarity ({stationarity_residual:.6e} <= \
                 {tolerance:.6e}) but its weighted support radius \
                 {support_radius:.6e} is not below the global-uniqueness radius \
                 {uniqueness_radius:.6e}"
            ),
            Self::FrechetMeanSupportNotLocalized {
                context,
                seed_spread,
                uniqueness_radius,
            } => write!(
                f,
                "{context}: the weighted support spreads {seed_spread:.6e} from its seed, \
                 at least twice the global-uniqueness radius {uniqueness_radius:.6e}, so no \
                 stationary point can be certified as the unique global mean"
            ),
            Self::PointOffUnitSphere {
                context,
                squared_norm_defect,
                band,
            } => write!(
                f,
                "{context}: the point is not unit-norm in f64: |‖p‖² − 1| = \
                 {squared_norm_defect:.3e} exceeds {band:.3e}, the widest an f64 normalization \
                 leaves it; normalize the point in f64 before passing it, e.g. p / ‖p‖"
            ),
        }
    }
}

impl std::error::Error for GeometryError {}

pub type GeometryResult<T> = Result<T, GeometryError>;

pub trait RiemannianManifold: Send + Sync {
    fn dim(&self) -> usize;

    fn ambient_dim(&self) -> usize {
        self.dim()
    }

    fn tangent_basis(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>>;

    fn exp_map(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>>;

    fn log_map(
        &self,
        p_from: ArrayView1<'_, f64>,
        p_to: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>>;

    fn parallel_transport(
        &self,
        point_along: ArrayView2<'_, f64>,
        vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>>;

    /// The metric's Gram matrix `G(x)` in flattened ambient coordinates.
    ///
    /// It holds `ambient_dim()²` doubles, so it is for callers that want the
    /// tensor itself: small manifolds, the Python `metric_tensor`, and the tests
    /// that check [`Self::metric_product`] against it. No solver in this crate
    /// forms it.
    fn metric_tensor(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Array2<f64>>;

    /// The metric product `G(x)·v` for an ambient vector `v` at `point`: the
    /// linear map [`Self::metric_tensor`] materializes, applied without forming
    /// it.
    ///
    /// Every metric inner product a solver takes goes through here, and each
    /// manifold applies its own structure: the embedded identity, the canonical
    /// Stiefel `Δ − ½Y(YᵀΔ)`, the affine-invariant SPD congruence `P⁻¹UP⁻¹`.
    /// There is no default through the dense tensor: for a Grassmann frame
    /// `Gr(16, 2560)` stored as a `40960`-vector that tensor is `40960²` doubles,
    /// 13.4 GB per product (#2946).
    fn metric_product(
        &self,
        point: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>>;

    fn christoffel_symbols(&self, point: ArrayView1<'_, f64>) -> GeometryResult<Vec<Array2<f64>>> {
        check_len("Christoffel point", point.len(), self.ambient_dim())?;
        Err(GeometryError::Unsupported(
            "Christoffel symbols require a manifold-specific local chart",
        ))
    }

    fn sectional_curvature(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_pair: (ArrayView1<'_, f64>, ArrayView1<'_, f64>),
    ) -> GeometryResult<f64>;

    fn project_tangent(
        &self,
        point: ArrayView1<'_, f64>,
        vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        // Default projection is the identity (Euclidean-flat tangent space).
        // Validate that BOTH the base point and the tangent vector live in the
        // ambient space so a caller passing a wrong-length vector fails fast
        // here rather than producing a silently mis-shaped tangent vector. The
        // tangent of `T_pM` is represented in the same ambient coordinates as
        // the point, so its length must equal `ambient_dim()` too.
        let expected = self.ambient_dim();
        if point.len() != expected {
            return Err(GeometryError::DimensionMismatch {
                context: "project_tangent point",
                expected,
                got: point.len(),
            });
        }
        if vec.len() != expected {
            return Err(GeometryError::DimensionMismatch {
                context: "project_tangent vector",
                expected,
                got: vec.len(),
            });
        }
        Ok(vec.to_owned())
    }

    /// Riemannian gradient of a scalar `f` raised from its **ambient Euclidean
    /// differential** `e` — the vector `∂f/∂x` in ambient coordinates that an
    /// objective returns from its `value_gradient`.
    ///
    /// The Riemannian gradient is the Riesz representative of the differential
    /// under the manifold metric `g`: the unique tangent vector `v` satisfying
    ///
    /// ```text
    ///   g_x(v, ξ) = Df_x[ξ] = ⟨e, ξ⟩   for every tangent ξ.
    /// ```
    ///
    /// Orthogonally projecting `e` onto the tangent space ([`Self::project_tangent`])
    /// produces `v` **only** for the embedded/identity metric. For a genuine
    /// Riemannian metric (affine-invariant SPD, canonical Stiefel, …) the
    /// differential must be *raised through the metric* — projecting alone gives
    /// the wrong direction and the wrong slope, so any model linear term or
    /// Armijo slope built from it is not even first-order accurate (issue #955).
    ///
    /// The default raises `e` in a tangent basis `B = tangent_basis(x)` against
    /// the metric, applied to the basis columns by [`Self::metric_product`]:
    ///
    /// ```text
    ///   v = B (Bᵀ G B)⁻¹ Bᵀ e.
    /// ```
    ///
    /// This is the Riesz representative for ANY basis `B` of `T_xM` (proof: for
    /// `ξ = B c`, `g_x(v, ξ) = eᵀ B (Bᵀ G B)⁻¹ (Bᵀ G B) c = eᵀ B c = ⟨e, ξ⟩`),
    /// and it collapses to the orthogonal tangent projection `B Bᵀ e` exactly
    /// when `B` is metric-orthonormal / the metric is the embedded one. It is the
    /// mathematically correct fallback, so a future non-identity-metric manifold
    /// is never silently first-order wrong.
    ///
    /// Manifolds whose tangent projection already coincides with this (every
    /// *embedded* manifold carrying the induced metric — Euclidean, Sphere,
    /// Circle, Torus, Grassmann) override with the O(m) `project_tangent`;
    /// manifolds with a slick closed form (SPD: `P·sym(E)·P`; Stiefel:
    /// `E − Y Eᵀ Y`) override with that, avoiding the `m × d` basis and its `d`
    /// metric products.
    fn riemannian_gradient(
        &self,
        point: ArrayView1<'_, f64>,
        euclidean_grad: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        let m = self.ambient_dim();
        check_len("riemannian_gradient point", point.len(), m)?;
        check_len(
            "riemannian_gradient euclidean_grad",
            euclidean_grad.len(),
            m,
        )?;
        let b = self.tangent_basis(point)?; // m × d
        let d = b.ncols();
        if d == 0 {
            // A zero-dimensional tangent space (no degrees of freedom): the only
            // tangent vector is 0.
            return Ok(Array1::<f64>::zeros(m));
        }
        // Bᵀ e (length d) and the Gram matrix Bᵀ G B (d × d), whose column j is
        // Bᵀ (G b_j): one metric product per basis column, never the m × m metric.
        let bte = b.t().dot(&euclidean_grad.to_owned());
        let mut btgb = Array2::<f64>::zeros((d, d));
        for j in 0..d {
            let gb_j = self.metric_product(point, b.column(j))?;
            check_len("riemannian_gradient metric product", gb_j.len(), m)?;
            btgb.column_mut(j).assign(&b.t().dot(&gb_j));
        }
        // Solve (BᵀGB) c = Bᵀ e for the basis coordinates of v, then v = B c.
        let c = inverse(&btgb)?.dot(&bte);
        Ok(b.dot(&c))
    }

    /// Take one metric-correct Riemannian gradient-descent step.
    ///
    /// `euclidean_grad` is the ambient Euclidean differential supplied by an
    /// external objective (for example, PyTorch). This method raises that
    /// differential through the manifold metric, scales the resulting tangent
    /// vector by `-learning_rate`, and retracts from `point`. Keeping the whole
    /// operation in the geometry layer prevents callers from accidentally
    /// retracting a merely projected Euclidean differential on manifolds whose
    /// metric is not the embedded Euclidean metric.
    fn riemannian_gradient_step(
        &self,
        point: ArrayView1<'_, f64>,
        euclidean_grad: ArrayView1<'_, f64>,
        learning_rate: f64,
    ) -> GeometryResult<Array1<f64>> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(GeometryError::InvalidPoint(
                "Riemannian gradient-step learning rate must be finite and positive",
            ));
        }
        // `euclidean_grad` is a differential/covector.  Raise it through the
        // metric first, then retract the resulting tangent vector:
        //
        //   e = df/dx,
        //   grad f = Raise_x(e),
        //   x_next = Retr_x(-eta grad f).
        //
        // Projecting e and retracting it directly is correct only for an
        // induced Euclidean metric, not for affine-SPD or canonical Stiefel.
        let gradient = self.riemannian_gradient(point, euclidean_grad)?;
        let step = gradient.mapv(|value| -learning_rate * value);
        self.retract(point, step.view())
    }

    fn retract(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        self.exp_map(point, tangent_vec)
    }

    /// Whether [`retract`](Self::retract) is at least a SECOND-ORDER retraction,
    /// i.e. `D²(f∘R_x)(0) = Hess f(x)` for all `f`, so the trust-region quadratic
    /// model built from the Riemannian Hessian is a valid second-order model of
    /// `f` along the retraction (issue #956).
    ///
    /// Manifolds whose `retract` is the exponential map or another second-order
    /// retraction return `true` (the default — the default `retract` *is*
    /// `exp_map`, which is second-order). A manifold exposing only a FIRST-ORDER
    /// retraction (e.g. the Grassmann QR retraction `qf(Y + Δ)`, whose
    /// acceleration at `0` is not normal to the manifold) must override this to
    /// `false`: the linear model term `Df_x[η]` is retraction-independent and
    /// stays correct, but the Riemannian-Hessian quadratic term is *not* the
    /// second derivative of `f∘R_x` and would corrupt the predicted-vs-actual
    /// reduction ratio `ρ` and hence the trust-region radius control. The trust
    /// region falls back to the first-order-correct Cauchy model in that case.
    fn retraction_is_second_order(&self) -> bool {
        true
    }

    /// The Riemannian Hessian applied to a tangent `ξ`, from an objective's ambient
    /// Euclidean derivatives: its gradient `e = ∇f(x)` and its Hessian product
    /// `∇²f(x)[ξ]`. On an embedded submanifold this is the tangent part of the Euclidean
    /// product plus the embedding's Weingarten term, which depends on `e`; a trust region
    /// that scores its quadratic model along a second-order retraction needs exactly this.
    ///
    /// The default refuses: a manifold declares the closed form it has rather than
    /// letting an objective pass a Euclidean product off as the Riemannian one.
    fn riemannian_hessian(
        &self,
        point: ArrayView1<'_, f64>,
        euclidean_grad: ArrayView1<'_, f64>,
        euclidean_hessian_product: ArrayView1<'_, f64>,
        tangent: ArrayView1<'_, f64>,
    ) -> GeometryResult<Array1<f64>> {
        let m = self.ambient_dim();
        check_len("riemannian_hessian point", point.len(), m)?;
        check_len("riemannian_hessian euclidean_grad", euclidean_grad.len(), m)?;
        check_len("riemannian_hessian euclidean_hessian_product", euclidean_hessian_product.len(), m)?;
        check_len("riemannian_hessian tangent", tangent.len(), m)?;
        Err(GeometryError::Unsupported(
            "riemannian_hessian: this manifold declares no Riemannian Hessian from Euclidean derivatives",
        ))
    }

    /// Vector–Jacobian product of the ambient map `exp_p(v)`.
    ///
    /// Given a cotangent `grad_output` w.r.t. the ambient output of
    /// [`exp_map`](Self::exp_map), return `(grad_point, grad_tangent)`, the
    /// pullbacks w.r.t. the base point `p` and the (raw, unprojected) tangent
    /// input `v`. This is the analytic backward used by reverse-mode autodiff
    /// wrappers (e.g. the Python `torch.autograd.Function` around
    /// `manifold_exp_map`); it must never be the silent straight-through
    /// identity for a curved manifold.
    ///
    /// The default is the exact VJP for *flat* manifolds, where
    /// `exp_p(v) = p + v` in ambient coordinates and so both Jacobians are the
    /// identity (Euclidean, Circle, Torus, and products thereof). Curved
    /// manifolds **must** override this with their analytic Jacobi-field VJP;
    /// a manifold without a closed form must override it to return an error
    /// rather than inherit the wrong identity default.
    fn exp_map_vjp(
        &self,
        point: ArrayView1<'_, f64>,
        tangent_vec: ArrayView1<'_, f64>,
        grad_output: ArrayView1<'_, f64>,
    ) -> GeometryResult<(Array1<f64>, Array1<f64>)> {
        let m = self.ambient_dim();
        check_len("exp_map_vjp point", point.len(), m)?;
        check_len("exp_map_vjp tangent", tangent_vec.len(), m)?;
        check_len("exp_map_vjp grad_output", grad_output.len(), m)?;
        Ok((grad_output.to_owned(), grad_output.to_owned()))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ManifoldSpec {
    Euclidean(usize),
    Circle,
    Sphere { intrinsic_dim: usize },
    Torus { dim: usize },
    Grassmann { k: usize, n: usize },
    Stiefel { k: usize, n: usize },
    Spd { n: usize },
    Product(Vec<ManifoldSpec>),
}

impl ManifoldSpec {
    /// Instantiate the concrete [`RiemannianManifold`] for this descriptor.
    ///
    /// Fallible because the constrained-frame families have nonempty domains:
    /// `Gr(k, n)` and `St(n, k)` exist only for `1 ≤ k ≤ n`. An out-of-domain
    /// descriptor is rejected here (and recursively for [`Product`] parts)
    /// before any dimension, projection, exponential, or curvature computation
    /// can run on a nonexistent manifold.
    ///
    /// [`Product`]: Self::Product
    pub fn build(&self) -> GeometryResult<Box<dyn RiemannianManifold>> {
        match self {
            Self::Euclidean(dim) => Ok(Box::new(crate::EuclideanManifold::new(*dim))),
            Self::Circle => Ok(Box::new(crate::CircleManifold::new())),
            Self::Sphere { intrinsic_dim } => {
                Ok(Box::new(crate::SphereManifold::new(*intrinsic_dim)))
            }
            Self::Torus { dim } => Ok(Box::new(crate::TorusManifold::new(*dim))),
            Self::Grassmann { k, n } => Ok(Box::new(crate::GrassmannManifold::new(*k, *n)?)),
            Self::Stiefel { k, n } => Ok(Box::new(crate::StiefelManifold::new(*k, *n)?)),
            Self::Spd { n } => Ok(Box::new(crate::SpdManifold::new(*n))),
            Self::Product(parts) => {
                let mut built = Vec::with_capacity(parts.len());
                for part in parts {
                    built.push(part.build()?);
                }
                Ok(Box::new(crate::ProductManifold::new(built)))
            }
        }
    }

    /// The descriptor every frontend exchanges for this manifold: `{"kind": …}` with the fields the Python descriptor
    /// classes carry (`euclidean` `dim`, `sphere` `intrinsic_dim`, `torus` `dim`, `grassmann`/`stiefel` `k` and `n`,
    /// `spd` `n`, `product` `parts`). [`Self::from_descriptor`] reads it back as the same spec.
    pub fn descriptor(&self) -> serde_json::Value {
        match self {
            Self::Euclidean(dim) => serde_json::json!({ "kind": "euclidean", "dim": dim }),
            Self::Circle => serde_json::json!({ "kind": "circle" }),
            Self::Sphere { intrinsic_dim } => {
                serde_json::json!({ "kind": "sphere", "intrinsic_dim": intrinsic_dim })
            }
            Self::Torus { dim } => serde_json::json!({ "kind": "torus", "dim": dim }),
            Self::Grassmann { k, n } => serde_json::json!({ "kind": "grassmann", "k": k, "n": n }),
            Self::Stiefel { k, n } => serde_json::json!({ "kind": "stiefel", "k": k, "n": n }),
            Self::Spd { n } => serde_json::json!({ "kind": "spd", "n": n }),
            Self::Product(parts) => serde_json::json!({
                "kind": "product",
                "parts": parts.iter().map(Self::descriptor).collect::<Vec<_>>(),
            }),
        }
    }

    /// Read a manifold descriptor. This is the one reader of the descriptor contract; every consumer that accepts a
    /// descriptor maps the spec it returns. It accepts `kind` or `type`, the field spellings the Python descriptor
    /// classes emit, and their aliases (`d` for a Euclidean or torus dimension, `n` or `dim` for a sphere's intrinsic
    /// dimension, `components` for a product's parts). Dimensions must be positive, and `Gr(k, n)` / `St(n, k)` require
    /// `k <= n`.
    pub fn from_descriptor(value: &serde_json::Value) -> Result<Self, String> {
        if let Some(name) = value.as_str() {
            return match name.to_ascii_lowercase().as_str() {
                "circle" | "s1" => Ok(Self::Circle),
                other => Err(format!("unknown manifold string {other:?}")),
            };
        }
        let obj = value
            .as_object()
            .ok_or_else(|| "manifold must be a string or object".to_string())?;
        let kind = obj
            .get("kind")
            .or_else(|| obj.get("type"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "manifold.kind is required".to_string())?
            .to_ascii_lowercase();
        let positive = |keys: &[&str], context: &str| -> Result<usize, String> {
            let value = keys
                .iter()
                .find_map(|key| obj.get(*key))
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| format!("{context} is required"))?;
            if value == 0 {
                return Err(format!("{context} must be > 0"));
            }
            usize::try_from(value).map_err(|_| format!("{context} exceeds usize::MAX"))
        };
        let frame = |family: &str, set: &str| -> Result<(usize, usize), String> {
            let k = positive(&["k"], &format!("{family}.k"))?;
            let n = positive(&["n"], &format!("{family}.n"))?;
            if k > n {
                return Err(format!(
                    "{family} manifold requires k <= n (got k={k}, n={n}): {set}"
                ));
            }
            Ok((k, n))
        };
        match kind.as_str() {
            "euclidean" => Ok(Self::Euclidean(positive(&["dim", "d"], "euclidean.dim")?)),
            "circle" | "s1" => Ok(Self::Circle),
            "sphere" => Ok(Self::Sphere {
                intrinsic_dim: positive(&["intrinsic_dim", "n", "dim"], "sphere.intrinsic_dim")?,
            }),
            "torus" => Ok(Self::Torus {
                dim: positive(&["dim", "d"], "torus.dim")?,
            }),
            "grassmann" => {
                let (k, n) = frame("grassmann", "Gr(k, n) is the set of k-dimensional subspaces of R^n")?;
                Ok(Self::Grassmann { k, n })
            }
            "stiefel" => {
                let (k, n) = frame(
                    "stiefel",
                    "St(n, k) is the set of k-frames (orthonormal columns) in R^n",
                )?;
                Ok(Self::Stiefel { k, n })
            }
            "spd" => Ok(Self::Spd {
                n: positive(&["n"], "spd.n")?,
            }),
            "product" => {
                let parts = obj
                    .get("parts")
                    .or_else(|| obj.get("components"))
                    .and_then(serde_json::Value::as_array)
                    .ok_or_else(|| "product manifold requires parts".to_string())?;
                parts
                    .iter()
                    .map(Self::from_descriptor)
                    .collect::<Result<Vec<_>, _>>()
                    .map(Self::Product)
            }
            other => Err(format!("unknown manifold kind {other:?}")),
        }
    }
}

#[cfg(test)]
mod descriptor_tests {
    use super::ManifoldSpec;

    fn every_variant() -> Vec<ManifoldSpec> {
        vec![
            ManifoldSpec::Euclidean(3),
            ManifoldSpec::Circle,
            ManifoldSpec::Sphere { intrinsic_dim: 2 },
            ManifoldSpec::Torus { dim: 3 },
            ManifoldSpec::Grassmann { k: 2, n: 5 },
            ManifoldSpec::Stiefel { k: 2, n: 4 },
            ManifoldSpec::Spd { n: 3 },
            ManifoldSpec::Product(vec![
                ManifoldSpec::Circle,
                ManifoldSpec::Euclidean(2),
                ManifoldSpec::Product(vec![ManifoldSpec::Sphere { intrinsic_dim: 1 }]),
            ]),
        ]
    }

    /// Every variant's descriptor reads back as the same spec, nested products included, so the emitter and the
    /// reader cannot drift apart without this test failing.
    #[test]
    fn descriptor_round_trips_every_variant() {
        for spec in every_variant() {
            let descriptor = spec.descriptor();
            assert_eq!(
                ManifoldSpec::from_descriptor(&descriptor),
                Ok(spec.clone()),
                "descriptor {descriptor} did not read back as {spec:?}"
            );
        }
    }

    /// The spellings `gamfit._manifold` emits (`torus` `d`, a cylinder as a circle-plus-Euclidean product) read as the
    /// same specs as the canonical descriptor.
    #[test]
    fn descriptor_aliases_read_as_the_canonical_spec() {
        let torus = serde_json::json!({ "kind": "torus", "d": 3 });
        assert_eq!(ManifoldSpec::from_descriptor(&torus), Ok(ManifoldSpec::Torus { dim: 3 }));
        let cylinder = serde_json::json!({
            "type": "product",
            "components": [{ "kind": "circle" }, { "kind": "euclidean", "dim": 2 }],
        });
        assert_eq!(
            ManifoldSpec::from_descriptor(&cylinder),
            Ok(ManifoldSpec::Product(vec![ManifoldSpec::Circle, ManifoldSpec::Euclidean(2)]))
        );
    }

    /// A zero dimension, an empty frame domain and an unknown kind are refused by name.
    #[test]
    fn descriptor_refuses_out_of_domain_and_unknown_kinds() {
        let zero = ManifoldSpec::from_descriptor(&serde_json::json!({ "kind": "euclidean", "dim": 0 }));
        assert_eq!(zero, Err("euclidean.dim must be > 0".to_string()));
        let frame = ManifoldSpec::from_descriptor(&serde_json::json!({ "kind": "grassmann", "k": 3, "n": 2 }));
        assert!(
            frame.as_ref().is_err_and(|message| message.contains("requires k <= n")),
            "Gr(3, 2) must be refused; got {frame:?}"
        );
        let unknown = ManifoldSpec::from_descriptor(&serde_json::json!({ "kind": "hyperbolic" }));
        assert_eq!(unknown, Err("unknown manifold kind \"hyperbolic\"".to_string()));
    }
}

pub(crate) const fn check_len(
    context: &'static str,
    got: usize,
    expected: usize,
) -> GeometryResult<()> {
    if got == expected {
        Ok(())
    } else {
        Err(GeometryError::DimensionMismatch {
            context,
            expected,
            got,
        })
    }
}

pub(crate) fn dot(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut out = 0.0;
    for i in 0..a.len() {
        out += a[i] * b[i];
    }
    out
}

/// Multi-GPU row-tiled matrix product `A·B`, fanned across **all** usable
/// devices.
///
/// `A` is `m×k` and `B` is `k×n`; the result is `m×n`. The single-device
/// `fast_ab` shim already offloads this GEMM, but it pins the launch to the
/// primary device. For a tall `A` (many independent output rows — the common
/// case when a manifold operation is applied to a large batch of points/atoms),
/// the rows split cleanly across the pool: we reshape `A` into a
/// `tiles × rows_per_tile × k` batch and call the broadcast-`B` strided-batched
/// GEMM, which [`crate::gpu::pool::scatter_batched`]es one cuBLAS call per device
/// on its own bound context (`b` is shared across every tile). The output tiles
/// are stitched back into the `m×n` result. Any leftover rows that don't fill a
/// whole tile, and the entire batch when the pool has one device / the workload
/// is below the multi-GPU floor / the runtime is unavailable, fall through to the
/// auto-dispatch `fast_ab` (single-device GPU or faer). f64 throughout, so the
/// result is identical regardless of which path produced it.
///
/// Choosing the tiling: the dispatch layer splits a batch across devices once
/// the batch reaches its multi-GPU batch floor
/// ([`GpuGemmDispatch::multi_gpu_batch_floor`](gam_linalg::gpu_hook::GpuGemmDispatch::multi_gpu_batch_floor)),
/// so the rows are cut into equal tiles of `⌊m/floor⌋` rows, at least `floor`
/// of them. Whether a batch of that shape is worth the GPU at all is the
/// dispatch policy's own decision.
pub(crate) fn fast_ab_rows_multi_gpu(
    a: ArrayView2<'_, f64>,
    b: ArrayView2<'_, f64>,
) -> Array2<f64> {
    use gam_linalg::faer_ndarray::fast_ab;
    let (m, k) = a.dim();
    let (kb, n) = b.dim();
    assert_eq!(k, kb, "fast_ab_rows_multi_gpu inner dimension mismatch");

    // Only worth the reshape/stitch overhead when the pool can split a batch at
    // all (more than one device) and there are at least as many rows as the
    // split needs tiles; otherwise the plain single-device shim is strictly
    // better.
    let floor = gam_linalg::gpu_hook::gpu_dispatch().and_then(|d| d.multi_gpu_batch_floor());
    if let Some(floor) = floor
        && floor > 0
        && m >= floor
        && n > 0
    {
        let rows_per_tile = m / floor;
        let tiles = m / rows_per_tile;
        let covered = tiles * rows_per_tile;
        // Reshape the first `covered` rows into a tiles×rows_per_tile×k batch
        // (row-major reshape is exactly the row-block tiling we want).
        let a3 = a
            .slice(ndarray::s![0..covered, ..])
            .to_owned()
            .into_shape_with_order((tiles, rows_per_tile, k));
        if let Ok(a3) = a3 {
            if let Some(result3) = gam_linalg::gpu_hook::gpu_dispatch()
                .and_then(|d| d.try_fast_ab_broadcast_b_batched(a3.view(), b.view()))
            {
                let mut out = Array2::<f64>::zeros((m, n));
                for t in 0..tiles {
                    let block = result3.index_axis(ndarray::Axis(0), t);
                    out.slice_mut(ndarray::s![t * rows_per_tile..(t + 1) * rows_per_tile, ..])
                        .assign(&block);
                }
                // Tail rows that didn't fill a whole tile finish on the
                // single-device shim; the result is bit-identical f64.
                if covered < m {
                    let tail = fast_ab(&a.slice(ndarray::s![covered..m, ..]), &b);
                    out.slice_mut(ndarray::s![covered..m, ..]).assign(&tail);
                }
                return out;
            }
        }
    }
    // Single device / small batch / no runtime: plain auto-dispatch GEMM.
    fast_ab(&a, &b)
}

pub(crate) fn norm(a: ArrayView1<'_, f64>) -> f64 {
    dot(a, a).sqrt()
}

pub(crate) fn identity(n: usize) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        out[[i, i]] = 1.0;
    }
    out
}

pub(crate) fn zero_christoffel(dim: usize) -> Vec<Array2<f64>> {
    (0..dim).map(|_| Array2::<f64>::zeros((dim, dim))).collect()
}

pub(crate) fn wrap_angle(theta: f64) -> f64 {
    let two_pi = std::f64::consts::PI * 2.0;
    (theta + std::f64::consts::PI).rem_euclid(two_pi) - std::f64::consts::PI
}

pub(crate) fn sym(a: &Array2<f64>) -> Array2<f64> {
    let mut out = a.clone();
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out[[i, j]] = 0.5 * (a[[i, j]] + a[[j, i]]);
        }
    }
    out
}

pub(crate) fn from_flat(
    v: ArrayView1<'_, f64>,
    rows: usize,
    cols: usize,
) -> GeometryResult<Array2<f64>> {
    check_len("flat matrix", v.len(), rows * cols)?;
    let mut out = Array2::<f64>::zeros((rows, cols));
    for i in 0..rows {
        for j in 0..cols {
            out[[i, j]] = v[i * cols + j];
        }
    }
    Ok(out)
}

pub(crate) fn flatten(a: &Array2<f64>) -> Array1<f64> {
    let mut out = Array1::<f64>::zeros(a.nrows() * a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out[i * a.ncols() + j] = a[[i, j]];
        }
    }
    out
}

/// Build a **Euclidean-orthonormal** basis of the tangent space at `point` by
/// modified Gram–Schmidt over the projected ambient standard basis.
///
/// The returned columns satisfy `Qᵀ Q = I` under the *ambient Euclidean* inner
/// product (the plain `dot`). This is the correct, intended basis for a
/// manifold whose Riemannian metric *is* the embedded Euclidean metric on its
/// horizontal tangent space — notably the **Grassmann** manifold, where the
/// tangent inner product is `tr(Δ₁ᵀΔ₂)`.
///
/// It is **not** metric-orthonormal for a manifold with a non-Euclidean metric
/// (Stiefel's canonical metric `⟨Δ₁,Δ₂⟩ = tr(Δ₁ᵀ(I−½YYᵀ)Δ₂)`, or SPD's
/// affine-invariant metric): for those, use
/// [`tangent_basis_metric_orthonormal`], which Gram–Schmidts under the
/// manifold's own metric.
///
/// This is the shared engine behind [`tangent_basis`](RiemannianManifold::tangent_basis)
/// for the matrix manifolds whose tangent space has no closed-form basis. It
/// projects every `e_{row,col}` of the `n × k` standard basis onto the tangent
/// space via `m.project_tangent`, then runs Gram–Schmidt with column pivoting
/// (see [`pivoted_projected_standard_basis`]) for exactly `m.dim()` steps.
/// Each caller keeps its own input validation and then delegates here, so the
/// numerically delicate orthogonalization order and selection logic live in
/// exactly one place.
pub(crate) fn projected_standard_basis_tangent<M: RiemannianManifold + ?Sized>(
    m: &M,
    point: ArrayView1<'_, f64>,
    n: usize,
    k: usize,
) -> GeometryResult<Array2<f64>> {
    pivoted_projected_standard_basis(m, point, n, k, false)
}

/// Gram–Schmidt with column pivoting over the projected standard basis.
///
/// Every step takes the candidate with the largest residual norm, normalizes
/// it, and orthogonalizes all remaining candidates against it, for exactly
/// `m.dim()` steps. No drop tolerance decides what counts as a direction. The
/// candidates span the tangent space, so while fewer than `m.dim()` columns
/// are chosen some residual is nonzero. Under the ambient inner product, with
/// `project_tangent` the orthogonal projector `P`, the residuals after `j`
/// steps are `R_j e_i` for the projector `R_j` onto the unchosen
/// `(dim − j)`-dimensional part of the tangent space. So `Σ_i ‖R_j e_i‖² =
/// tr R_j = dim − j`, and the chosen residual is at least `(n·k)^{-1/2}`: a
/// genuine direction, never rounding. A largest residual that is not positive
/// means the projection spans fewer than `m.dim()` directions, which is refused.
///
/// Under the manifold metric (`metric`), every candidate carries its image
/// `G·c` beside it. Gram–Schmidt updates are linear, so the image of
/// `c − ⟨q,c⟩_G q` is `G c − ⟨q,c⟩_G G q`, and every inner product
/// `⟨a,c⟩_G = aᵀ(G c)` is a dot against a carried image: one metric product per
/// candidate in total, and the `m × m` metric is never formed.
fn pivoted_projected_standard_basis<M: RiemannianManifold + ?Sized>(
    m: &M,
    point: ArrayView1<'_, f64>,
    n: usize,
    k: usize,
    metric: bool,
) -> GeometryResult<Array2<f64>> {
    let mut candidates: Vec<Array1<f64>> = Vec::with_capacity(n * k);
    for col in 0..k {
        for row in 0..n {
            let mut e = Array2::<f64>::zeros((n, k));
            e[[row, col]] = 1.0;
            candidates.push(m.project_tangent(point, flatten(&e).view())?);
        }
    }
    // `images[i] = G·candidates[i]` under the metric; empty under the ambient
    // inner product, where each candidate is its own image.
    let mut images: Vec<Array1<f64>> = Vec::with_capacity(if metric { candidates.len() } else { 0 });
    if metric {
        for candidate in &candidates {
            let image = m.metric_product(point, candidate.view())?;
            check_len("tangent basis metric product", image.len(), candidate.len())?;
            images.push(image);
        }
    }
    let dim = m.dim();
    let mut out = Array2::<f64>::zeros((m.ambient_dim(), dim));
    for j in 0..dim {
        let mut best = 0usize;
        let mut best_norm = 0.0_f64;
        for (index, candidate) in candidates.iter().enumerate() {
            let image = if metric {
                images[index].view()
            } else {
                candidate.view()
            };
            let candidate_norm = dot(candidate.view(), image).max(0.0).sqrt();
            if candidate_norm > best_norm {
                best = index;
                best_norm = candidate_norm;
            }
        }
        if !(best_norm > 0.0) {
            return Err(GeometryError::Singular(
                "tangent basis: the projected standard basis spans fewer than dim() directions",
            ));
        }
        let q = candidates.swap_remove(best) / best_norm;
        if metric {
            let gq = images.swap_remove(best) / best_norm;
            for (candidate, image) in candidates.iter_mut().zip(images.iter_mut()) {
                let proj = dot(q.view(), image.view());
                *candidate -= &(&q * proj);
                *image -= &(&gq * proj);
            }
        } else {
            for candidate in &mut candidates {
                let proj = dot(q.view(), candidate.view());
                *candidate -= &(&q * proj);
            }
        }
        out.column_mut(j).assign(&q);
    }
    Ok(out)
}

/// Build a **metric-orthonormal** basis of the tangent space at `point`, i.e. a
/// set of columns `Q` satisfying `Qᵀ W Q = I` where `W` is the manifold's
/// Riemannian metric in flattened ambient coordinates.
///
/// This is the correct tangent basis for a manifold whose metric is **not** the
/// embedded Euclidean inner product — Stiefel's canonical metric
/// `⟨Δ₁,Δ₂⟩ = tr(Δ₁ᵀ(I−½YYᵀ)Δ₂)` and SPD's affine-invariant metric. (For a
/// Euclidean-metric manifold like Grassmann, `W = I` and this coincides with
/// [`projected_standard_basis_tangent`].)
///
/// Same pivoted projected-standard-basis walk as the Euclidean routine, but
/// every inner product is the metric inner product `⟨u,v⟩_W = uᵀ W v`, taken
/// against images carried from [`RiemannianManifold::metric_product`]: pivots
/// are chosen by `‖v‖_W = sqrt(⟨v,v⟩_W)`, Gram–Schmidt projections subtract
/// `⟨q,v⟩_W · q`, and the chosen columns are normalized by `‖v‖_W`, so the
/// resulting `Q` is orthonormal *in the manifold's metric*.
///
/// Concretely on `St(3, 2)` at `Y = [e₁, e₂]`, the vertical tangent
/// `Δ = Y·[[0,−1],[1,0]]` has Euclidean norm² 2 but canonical-metric norm² 1, so
/// a metric-orthonormal basis must reflect that — the Euclidean routine would
/// mis-scale it.
pub(crate) fn tangent_basis_metric_orthonormal<M: RiemannianManifold + ?Sized>(
    m: &M,
    point: ArrayView1<'_, f64>,
    n: usize,
    k: usize,
) -> GeometryResult<Array2<f64>> {
    pivoted_projected_standard_basis(m, point, n, k, true)
}

/// Thin/compact Gram–Schmidt QR factorization `A = Q·R` for an `n×k` input
/// (`n ≥ k`). The returned `Q` is `n×k` with **orthonormal columns**
/// (`QᵀQ = I`) and `R` is `k×k` upper-triangular.
///
/// On a rank-deficient column (residual ≈ 0 after orthogonalizing against the
/// previously accepted columns) the diagonal `R[j, j]` is set to 0 and a
/// *fallback* unit column is synthesized so the column count stays `k` and `Q`
/// remains a valid orthonormal frame. The fallback is a standard axis `e_a`
/// Gram–Schmidted against ALL previously accepted columns and renormalized; if
/// that residual also vanishes (the axis lies in the accepted span) the next
/// axis is tried, until an axis with a nonzero orthogonal residual is found.
/// Simply planting `e_j` (the old behavior) breaks orthonormality — e.g. two
/// identical columns `(1,1)/√2` would yield a fallback `e₂` with
/// `q₁·q₂ = 1/√2 ≠ 0`.
pub(crate) fn qr_thin(a: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let n = a.nrows();
    let k = a.ncols();
    let mut q = Array2::<f64>::zeros((n, k));
    let mut r = Array2::<f64>::zeros((k, k));
    for j in 0..k {
        let mut v = a.column(j).to_owned();
        // `j` projections (an `n`-term inner product and `n` subtractions each)
        // and the residual's `n`-term norm round at most by this growth factor
        // times the column's own norm; a residual inside it is the column lying
        // in the span of the accepted columns.
        let rounding = gam_linalg::roundoff::accumulation_growth(n * (2 * j + 1));
        let column_band = rounding * norm(v.view());
        for i in 0..j {
            let qi = q.column(i);
            let rij = dot(qi, v.view());
            r[[i, j]] = rij;
            for row in 0..n {
                v[row] -= rij * q[[row, i]];
            }
        }
        let nrm = norm(v.view());
        if nrm > column_band {
            r[[j, j]] = nrm;
            for row in 0..n {
                q[[row, j]] = v[row] / nrm;
            }
        } else {
            // Rank-deficient column: `R[j, j] = 0`. Synthesize a fallback unit
            // column orthogonal to ALL accepted columns 0..j by Gram–Schmidting
            // a standard axis against them; try successive axes until one has a
            // nonzero orthogonal residual (always succeeds for j < n since the
            // accepted columns span a j-dimensional subspace of ℝⁿ, leaving an
            // (n−j)-dimensional orthogonal complement that at least one axis
            // touches).
            r[[j, j]] = 0.0;
            for axis in 0..n {
                let mut f = Array1::<f64>::zeros(n);
                f[axis] = 1.0;
                for i in 0..j {
                    let qi = q.column(i);
                    let proj = dot(qi, f.view());
                    for row in 0..n {
                        f[row] -= proj * q[[row, i]];
                    }
                }
                let fnrm = norm(f.view());
                // The same `j` projections of a unit axis: the growth factor
                // alone is the band.
                if fnrm > rounding {
                    for row in 0..n {
                        q[[row, j]] = f[row] / fnrm;
                    }
                    break;
                }
            }
        }
    }
    (q, r)
}

pub(crate) fn inverse(a: &Array2<f64>) -> GeometryResult<Array2<f64>> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(GeometryError::Singular("inverse requires a square matrix"));
    }
    // Gauss–Jordan with partial pivoting is backward stable to `n·ε·max|a_ij|`,
    // so a best pivot inside that band cannot be told from a singular column.
    let elimination_band =
        n as f64 * f64::EPSILON * a.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let mut aug = Array2::<f64>::zeros((n, 2 * n));
    for i in 0..n {
        for j in 0..n {
            aug[[i, j]] = a[[i, j]];
        }
        aug[[i, n + i]] = 1.0;
    }
    for col in 0..n {
        let mut pivot = col;
        let mut best = aug[[col, col]].abs();
        for row in col + 1..n {
            let val = aug[[row, col]].abs();
            if val > best {
                best = val;
                pivot = row;
            }
        }
        if best <= elimination_band {
            return Err(GeometryError::Singular("matrix inverse pivot underflow"));
        }
        if pivot != col {
            for j in 0..2 * n {
                let tmp = aug[[col, j]];
                aug[[col, j]] = aug[[pivot, j]];
                aug[[pivot, j]] = tmp;
            }
        }
        let scale = aug[[col, col]];
        for j in 0..2 * n {
            aug[[col, j]] /= scale;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[[row, col]];
            for j in 0..2 * n {
                aug[[row, j]] -= factor * aug[[col, j]];
            }
        }
    }
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            out[[i, j]] = aug[[i, n + j]];
        }
    }
    Ok(out)
}

/// Symmetric eigendecomposition of the symmetrized input through the workspace's
/// one self-adjoint eigensolver (`gam_linalg::faer_ndarray::FaerEigh`); the
/// eigenvectors are the columns of the returned matrix.
///
/// This replaced a private classical Jacobi sweep that stopped once the largest
/// off-diagonal fell below `1e-13·‖A‖_F` within a `64·n²` rotation budget: one
/// owner, and a backward-stable decomposition instead of a chosen stopping rule.
pub(crate) fn symmetric_eigen(a: &Array2<f64>) -> GeometryResult<(Array1<f64>, Array2<f64>)> {
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    if a.nrows() != a.ncols() {
        return Err(GeometryError::InvalidPoint(
            "symmetric eigensolver requires square input",
        ));
    }
    sym(a)
        .eigh(Side::Lower)
        .map_err(|_| GeometryError::Singular("symmetric eigendecomposition failed"))
}

/// `V·diag(d)·Vᵀ`.
pub(crate) fn spectral_reconstruct(evecs: &Array2<f64>, diagonal: &Array1<f64>) -> Array2<f64> {
    use gam_linalg::faer_ndarray::{fast_ab, fast_abt};
    fast_abt(&fast_ab(evecs, &Array2::from_diag(diagonal)), evecs)
}

/// Pull a symmetric cotangent back through the derivative of a matrix function at
/// `A = V·diag(λ)·Vᵀ`. The Daleckii–Krein map `H ↦ V (Φ ∘ (Vᵀ H V)) Vᵀ` is its own adjoint
/// in the Frobenius pairing, because the divided differences `Φ` are symmetric.
pub(crate) fn spectral_pullback(
    evecs: &Array2<f64>,
    evals: &Array1<f64>,
    divided_difference: impl Fn(f64, f64) -> f64,
    cotangent: &Array2<f64>,
) -> Array2<f64> {
    use gam_linalg::faer_ndarray::{fast_ab, fast_abt, fast_atb};
    let mut inner = fast_ab(&fast_atb(evecs, cotangent), evecs);
    for ((i, j), value) in inner.indexed_iter_mut() {
        *value *= divided_difference(evals[i], evals[j]);
    }
    fast_abt(&fast_ab(evecs, &inner), evecs)
}

/// `f(A)` for a symmetric `A` whose eigenvalues must be positive.
pub(crate) fn spectral_map_spd(
    a: &Array2<f64>,
    f: impl Fn(f64) -> GeometryResult<f64>,
) -> GeometryResult<Array2<f64>> {
    spectral_map_symmetric(a, |value| {
        if value <= 0.0 || !value.is_finite() {
            return Err(GeometryError::InvalidPoint(
                "SPD eigenvalue is not positive",
            ));
        }
        f(value)
    })
}

/// `f(A)` for a symmetric `A`.
pub(crate) fn spectral_map_symmetric(
    a: &Array2<f64>,
    f: impl Fn(f64) -> GeometryResult<f64>,
) -> GeometryResult<Array2<f64>> {
    let (evals, evecs) = symmetric_eigen(a)?;
    let mapped = evals.iter().map(|&value| f(value)).collect::<GeometryResult<_>>()?;
    Ok(spectral_reconstruct(&evecs, &mapped))
}

/// Thin singular value decomposition of a tall matrix `Y` (`n × k`, `n ≥ k`)
/// via the symmetric eigendecomposition of the small `k × k` Gram matrix
/// `YᵀY = V Σ² Vᵀ`: returns `(U, σ, V)` with `Y = U diag(σ) Vᵀ`, where `U` is
/// `n × k` with orthonormal columns spanning `range(Y)`, `σ` holds the singular
/// values, and `V` is `k × k` orthogonal. Forming the Gram keeps the
/// eigenproblem at the small dimension `k`; the two products that carry the
/// large ambient dimension `n` (`YᵀY` and `U = Y V Σ⁻¹`) are GPU-dispatched.
///
/// A numerically-zero singular value leaves the corresponding `U` column zero
/// rather than dividing through, which is what the Grassmann/Stiefel geodesic
/// needs (a zero singular value is a vanishing principal angle); a caller
/// requiring full rank inspects `σ` itself. The Gram's eigensolve is backward
/// stable to `k·ε·max λ`, so a direction whose Gram eigenvalue lies inside that
/// band has no resolved singular value.
pub(crate) fn thin_svd_gram(
    y: &Array2<f64>,
) -> GeometryResult<(Array2<f64>, Array1<f64>, Array2<f64>)> {
    use gam_linalg::faer_ndarray::{fast_ab, fast_atb};
    let (n, k) = y.dim();
    let gram = fast_atb(y, y);
    let (evals, v) = symmetric_eigen(&gram)?;
    let yv = fast_ab(y, &v);
    let eigensolve_band =
        k as f64 * f64::EPSILON * evals.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let mut sigma = Array1::<f64>::zeros(k);
    let mut u = Array2::<f64>::zeros((n, k));
    for j in 0..k {
        sigma[j] = evals[j].max(0.0).sqrt();
        if evals[j] > eigensolve_band {
            let inv_sigma = 1.0 / sigma[j];
            for i in 0..n {
                u[[i, j]] = yv[[i, j]] * inv_sigma;
            }
        }
    }
    Ok((u, sigma, v))
}

/// Dense matrix exponential `exp(A)` via scaling-and-squaring with a truncated
/// Taylor series. The Frobenius norm of `A` is driven below 1/4 by repeated
/// halving (`A → A / 2^s`), where Taylor converges rapidly and stably; the
/// result is then squared `s` times. With the scaled norm `θ < 1/4`, the
/// degree-12 Taylor tail is bounded by `θ^{13} / 13! · 1/(1 - θ)`; since `13! ≈
/// 6.23e9`, this is below `4·0.25^{13}/6.23e9 ≈ 3.8e-18`, i.e. under one f64 ulp,
/// so the fixed degree truly reaches full f64 precision (the `< 1/2` threshold
/// previously used left a ~2e-14 tail, two orders above an ulp). This is the
/// standard, exact algorithm; no eigendecomposition is assumed (the inputs here
/// are the non-normal canonical-metric block matrices on Stiefel, which are
/// skew-like but not symmetric, so `spectral_map_*` does not apply).
pub fn matrix_exp(a: &Array2<f64>) -> GeometryResult<Array2<f64>> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(GeometryError::InvalidPoint(
            "matrix exponential requires square input",
        ));
    }
    if !a.iter().all(|v| v.is_finite()) {
        return Err(GeometryError::InvalidPoint(
            "matrix exponential requires finite entries",
        ));
    }
    // Frobenius norm; choose the squaring count so the scaled matrix has norm
    // below 1/4, which keeps the degree-12 Taylor truncation under one f64 ulp.
    let mut frob = 0.0;
    for v in a.iter() {
        frob += v * v;
    }
    let frob = frob.sqrt();
    let squarings = if frob > 0.25 {
        (frob / 0.25).log2().ceil() as i32
    } else {
        0
    };
    let scale = 2.0_f64.powi(squarings);
    let a_scaled = a / scale;

    // exp(A_scaled) = sum_{k>=0} A_scaled^k / k! by term recurrence:
    //   term_k = term_{k-1} · A_scaled / k.
    // Both the Taylor term recurrence and the scaling-and-squaring use dense
    // n×n products; GPU-dispatch them via fast_ab for large blocks.
    use gam_linalg::faer_ndarray::fast_ab;
    let mut result = identity(n);
    let mut term = identity(n);
    for k in 1..=12 {
        term = fast_ab(&term, &a_scaled) / (k as f64);
        result = result + &term;
    }
    // exp(A) = exp(A_scaled)^{2^squarings}.
    for _ in 0..squarings {
        result = fast_ab(&result, &result);
    }
    Ok(result)
}

/// Principal real logarithm of a real **orthogonal** matrix `V`, returned as
/// the skew-symmetric `S` with `exp(S) = V`.
///
/// Rather than reach for a general (Schur-based) matrix logarithm — which the
/// linear-algebra backend does not expose — this exploits the structure of an
/// orthogonal matrix. Split `V = M + K` into its symmetric and skew parts
///
/// ```text
///   M = ½(V + Vᵀ)   (symmetric, eigenvalues cos θⱼ ∈ [−1, 1])
///   K = ½(V − Vᵀ)   (skew)
/// ```
///
/// For an orthogonal (hence normal) `V`, `M` and `K` are both polynomials in
/// `V`, so they **commute** and are simultaneously block-diagonalizable. In an
/// eigenbasis `Q` of the symmetric `M` (which the self-adjoint eigensolver
/// returns), `K̃ = QᵀKQ` is block-diagonal across distinct eigenvalues of `M`.
/// On each 2-D rotation plane `M` has the degenerate eigenvalue `cos θ` and `K`
/// acts as a skew `[[0,−sin θ],[sin θ,0]]`, whose principal logarithm is the
/// same skew matrix scaled by `θ / sin θ`. Because `cos θ ↦ θ = arccos(cos θ)`
/// is single-valued on `(0, π)`, the scale `c(λ) = arccos(λ)/√(1−λ²)` is a
/// well-defined function of the eigenvalue `λ` of `M`, independent of the
/// arbitrary in-plane basis the eigensolver picks. The whole logarithm is then
///
/// ```text
///   S = Q · (c(λ̄ᵢⱼ) ⊙ K̃) · Qᵀ ,    λ̄ᵢⱼ = ½(λᵢ + λⱼ),
/// ```
///
/// the element-wise scaling being exact on-block (where `λᵢ = λⱼ`) and
/// multiplying a numerically-zero entry off-block (where `K̃ᵢⱼ ≈ 0` because the
/// blocks are decoupled). The scaling is symmetric in `(i, j)`, so `S` stays
/// skew.
///
/// An eigenvalue `λ → −1` is a rotation by `π`: the geodesic to that point is
/// not unique (it is the cut locus / beyond the injectivity radius), so the
/// principal logarithm does not exist. We refuse rather than return a value
/// that silently picks one of the two equal-length geodesics.
pub fn skew_log_orthogonal(v: &Array2<f64>) -> GeometryResult<Array2<f64>> {
    use faer::Side;
    use gam_linalg::faer_ndarray::{FaerEigh, fast_ab, fast_abt, fast_atb};

    let n = v.nrows();
    if v.ncols() != n {
        return Err(GeometryError::InvalidPoint(
            "matrix logarithm requires a square matrix",
        ));
    }
    if !v.iter().all(|x| x.is_finite()) {
        return Err(GeometryError::InvalidPoint(
            "matrix logarithm requires finite entries",
        ));
    }
    let mut m = Array2::<f64>::zeros((n, n));
    let mut k = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            m[[i, j]] = 0.5 * (v[[i, j]] + v[[j, i]]);
            k[[i, j]] = 0.5 * (v[[i, j]] - v[[j, i]]);
        }
    }
    let (evals, q) = m.eigh(Side::Lower).map_err(|_| {
        GeometryError::Singular("matrix logarithm: symmetric eigendecomposition failed")
    })?;
    // A rotation by π (eigenvalue −1 of V) is the cut locus: the logarithm is
    // not single-valued there. Detect it from M's spectrum directly — on such a
    // plane sin θ = 0 so K carries no signal and an element-wise scaling would
    // silently drop the π rotation. V is orthogonal only to the defect
    // `‖VᵀV − I‖_F` it arrives with, which bounds how far M's spectrum sits from
    // that of the nearest orthogonal matrix, so an eigenvalue within that defect,
    // the `n·γ_n` rounding of measuring it and the eigensolver band `n·ε` of −1 is
    // a rotation by π (or a reflection) to working precision.
    let vtv = fast_atb(v, v);
    let mut defect_sq = 0.0;
    for i in 0..n {
        for j in 0..n {
            let e = vtv[[i, j]] - if i == j { 1.0 } else { 0.0 };
            defect_sq += e * e;
        }
    }
    let cut_locus_band = defect_sq.sqrt()
        + n as f64 * gam_linalg::roundoff::accumulation_growth(n)
        + n as f64 * f64::EPSILON;
    if evals.iter().any(|&lam| lam + 1.0 <= cut_locus_band) {
        return Err(GeometryError::Unsupported(
            "matrix logarithm undefined: rotation angle at π (beyond the injectivity radius)",
        ));
    }
    let kt = fast_ab(&fast_atb(&q, &k), &q); // K̃ = Qᵀ K Q
    let mut st = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            let lam = (0.5 * (evals[i] + evals[j])).clamp(-1.0, 1.0);
            let sin_theta = (1.0 - lam * lam).max(0.0).sqrt();
            // c(λ) = θ / sin θ, with the removable singularity at θ = 0
            // (λ = 1) taken in the limit c → 1. The float just below 1 already
            // gives sin θ ≈ 1.5e-8, so the limit is needed exactly at sin θ = 0.
            let scale = if sin_theta == 0.0 {
                1.0
            } else {
                lam.acos() / sin_theta
            };
            st[[i, j]] = scale * kt[[i, j]];
        }
    }
    let s = fast_abt(&fast_ab(&q, &st), &q); // Q S̃ Qᵀ
    // Project out the rounding-level symmetric part so the result is exactly
    // skew, as the logarithm of an orthogonal matrix must be.
    let mut out = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            out[[i, j]] = 0.5 * (s[[i, j]] - s[[j, i]]);
        }
    }
    Ok(out)
}

/// Complete the `m × p` matrix `cols` (assumed to have orthonormal columns) to
/// a full `m × m` orthogonal matrix `[cols | C]`, returning the completion in
/// place: the first `p` columns are `cols`, the remaining `m − p` are an
/// orthonormal basis of the orthogonal complement of `cols`'s column space.
///
/// The complement is built by Gram–Schmidt-ing the standard axes `e₀ … e_{m−1}`
/// (in order) against the accumulated columns, with one reorthogonalization
/// pass for numerical safety. Taking the axes in order means that when `cols`
/// is `[Iₚ; 0]` the completion is exactly `[0; I_{m−p}]`, so the assembled
/// matrix is the identity — the property the Stiefel logarithm relies on to
/// start its iteration near `I₂ₚ` for nearby frames. The result is forced into
/// `SO(m)` (determinant `+1`) by flipping the sign of the last completion
/// column when needed, so its principal logarithm is skew-symmetric.
pub(crate) fn orthonormal_completion(cols: &Array2<f64>) -> Array2<f64> {
    let m = cols.nrows();
    let p = cols.ncols();
    let mut basis = Array2::<f64>::zeros((m, m));
    for j in 0..p {
        for i in 0..m {
            basis[[i, j]] = cols[[i, j]];
        }
    }
    let mut filled = p;
    let mut axis = 0usize;
    while filled < m && axis < m {
        let mut f = Array1::<f64>::zeros(m);
        f[axis] = 1.0;
        // Two Gram–Schmidt passes against the columns accepted so far.
        for _ in 0..2 {
            for c in 0..filled {
                let col = basis.column(c);
                let proj = dot(col, f.view());
                for i in 0..m {
                    f[i] -= proj * basis[[i, c]];
                }
            }
        }
        let nrm = norm(f.view());
        // Two passes of `filled` projections (an `m`-term inner product and `m`
        // subtractions each) and the `m`-term norm of a unit axis round by at
        // most this growth factor; a residual inside it is an axis in the span.
        if nrm > gam_linalg::roundoff::accumulation_growth(m * (4 * filled + 1)) {
            for i in 0..m {
                basis[[i, filled]] = f[i] / nrm;
            }
            filled += 1;
        }
        axis += 1;
    }
    // Force det = +1 so the completion lies in SO(m) and its principal log is
    // skew. det of an orthogonal matrix is ±1; flip the last *appended* column
    // if −1. When nothing was appended (`p == m`, e.g. a square input) the
    // input columns are returned untouched — flipping one would corrupt the
    // caller's frame, and a square input's orientation is the caller's to own.
    if filled == m && m > p && matrix_det(&basis) < 0.0 {
        for i in 0..m {
            basis[[i, m - 1]] = -basis[[i, m - 1]];
        }
    }
    basis
}

/// Determinant via Gaussian elimination with partial pivoting. Used only for
/// small orientation checks (e.g. forcing a completion into `SO(n)`); not a
/// hot path.
pub(crate) fn matrix_det(a: &Array2<f64>) -> f64 {
    let n = a.nrows();
    if n == 0 || a.ncols() != n {
        return 1.0;
    }
    let mut lu = a.clone();
    let mut det = 1.0_f64;
    for col in 0..n {
        // Partial pivot.
        let mut pivot = col;
        let mut best = lu[[col, col]].abs();
        for r in (col + 1)..n {
            let v = lu[[r, col]].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best == 0.0 {
            return 0.0;
        }
        if pivot != col {
            for c in 0..n {
                lu.swap([col, c], [pivot, c]);
            }
            det = -det;
        }
        det *= lu[[col, col]];
        for r in (col + 1)..n {
            let factor = lu[[r, col]] / lu[[col, col]];
            for c in col..n {
                lu[[r, c]] -= factor * lu[[col, c]];
            }
        }
    }
    det
}

/// Cholesky factor `L` of a symmetric positive-definite matrix (`A = L Lᵀ`).
///
/// This is a *positive-definiteness* test, not a conditioning test: a genuine
/// SPD matrix of any scale (e.g. `[[1e-16]]`, or `diag(1, 1e-13)`) must factor
/// successfully. A pivot `a_jj − Σ_{k<j} l_jk²` is one rounded square and one
/// subtraction per eliminated term, so it rounds by at most
/// `γ_{2j+1}·(|a_jj| + Σ_{k<j} l_jk²)`. A pivot is rejected when it is
/// non-finite or lies inside that band: a zero, negative, or roundoff pivot is
/// an indefinite or singular direction, while a pivot that is merely small
/// relative to the rest of the matrix is resolved and factors.
///
/// Callers needing a *conditioning* margin (a lower bound on the smallest
/// eigenvalue) must check that separately. No current caller (only
/// `SpdManifold::matrix`, which validates SPD membership) depends on a
/// conditioning margin here.
pub(crate) fn cholesky_spd(a: &Array2<f64>) -> GeometryResult<Array2<f64>> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(GeometryError::InvalidPoint(
            "Cholesky requires square input",
        ));
    }
    let mut l = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[[i, j]];
            let mut magnitude = sum.abs();
            for k in 0..j {
                let term = l[[i, k]] * l[[j, k]];
                sum -= term;
                magnitude += term.abs();
            }
            if i == j {
                let pivot_band = gam_linalg::roundoff::accumulation_growth(2 * j + 1) * magnitude;
                if !sum.is_finite() || sum <= pivot_band {
                    return Err(GeometryError::InvalidPoint(
                        "matrix is not positive definite",
                    ));
                }
                l[[i, j]] = sum.sqrt();
            } else {
                l[[i, j]] = sum / l[[j, j]];
            }
        }
    }
    Ok(l)
}

#[cfg(test)]
mod cholesky_tests {
    use super::{GeometryError, cholesky_spd};
    use ndarray::Array2;

    /// A genuine SPD matrix with a uniformly tiny spectrum (`[[1e-16]]`) must
    /// factor: the issue is positive-definiteness, not absolute scale. The old
    /// absolute `1e-12` floor wrongly rejected it.
    #[test]
    fn cholesky_accepts_tiny_spd() {
        let mut a = Array2::<f64>::zeros((1, 1));
        a[[0, 0]] = 1.0e-16;
        let l = cholesky_spd(&a).expect("tiny positive 1x1 must be SPD");
        assert!((l[[0, 0]] - 1.0e-8).abs() <= 1.0e-16);
    }

    /// A well-scaled SPD matrix factors and reproduces `L Lᵀ = A`.
    #[test]
    fn cholesky_accepts_well_scaled_spd() {
        // [[4, 2], [2, 3]] is SPD (eigenvalues ≈ 5.56, 1.44).
        let mut a = Array2::<f64>::zeros((2, 2));
        a[[0, 0]] = 4.0;
        a[[0, 1]] = 2.0;
        a[[1, 0]] = 2.0;
        a[[1, 1]] = 3.0;
        let l = cholesky_spd(&a).expect("well-scaled SPD must factor");
        let recon = l.dot(&l.t());
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (recon[[i, j]] - a[[i, j]]).abs() <= 1.0e-12,
                    "L Lᵀ != A at ({i},{j})"
                );
            }
        }
    }

    /// A zero pivot (singular) and an indefinite matrix must be rejected as not
    /// positive definite — the scale-relative floor still catches the genuine
    /// non-PD case.
    #[test]
    fn cholesky_rejects_zero_and_indefinite() {
        let zero = Array2::<f64>::zeros((1, 1));
        match cholesky_spd(&zero) {
            Err(GeometryError::InvalidPoint(_)) => {}
            other => panic!("expected non-PD rejection of zero pivot, got {other:?}"),
        }
        // [[1, 2], [2, 1]] has eigenvalues 3 and −1 (indefinite): the Schur
        // complement pivot 1 − 4 = −3 is negative.
        let mut indef = Array2::<f64>::zeros((2, 2));
        indef[[0, 0]] = 1.0;
        indef[[0, 1]] = 2.0;
        indef[[1, 0]] = 2.0;
        indef[[1, 1]] = 1.0;
        match cholesky_spd(&indef) {
            Err(GeometryError::InvalidPoint(_)) => {}
            other => panic!("expected non-PD rejection of indefinite matrix, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod qr_thin_tests {
    use super::qr_thin;
    use ndarray::Array2;

    /// Two identical columns make the second residual vanish; the fallback axis
    /// must be Gram–Schmidted against the first accepted column so `QᵀQ = I`.
    /// The old behavior planted `e₂` directly, giving `q₁·q₂ = 1/√2`.
    #[test]
    fn qr_thin_duplicated_columns_orthonormal() {
        let mut a = Array2::<f64>::zeros((2, 2));
        // Both columns = (1, 1).
        a[[0, 0]] = 1.0;
        a[[1, 0]] = 1.0;
        a[[0, 1]] = 1.0;
        a[[1, 1]] = 1.0;
        let (q, r) = qr_thin(&a);
        // Deficient second column ⇒ R[1,1] = 0.
        assert!(
            r[[1, 1]].abs() <= 1.0e-14,
            "deficient column must set R[1,1]=0"
        );
        let gram = q.t().dot(&q);
        for i in 0..2 {
            for j in 0..2 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (gram[[i, j]] - want).abs() <= 1.0e-12,
                    "QᵀQ != I at ({i},{j}): got {}",
                    gram[[i, j]]
                );
            }
        }
    }

    /// A full-rank input still gives `QᵀQ = I` and reconstructs `A = QR`.
    #[test]
    fn qr_thin_full_rank_reconstructs() {
        let mut a = Array2::<f64>::zeros((3, 2));
        a[[0, 0]] = 1.0;
        a[[1, 0]] = 1.0;
        a[[2, 0]] = 0.0;
        a[[0, 1]] = 1.0;
        a[[1, 1]] = 0.0;
        a[[2, 1]] = 1.0;
        let (q, r) = qr_thin(&a);
        let gram = q.t().dot(&q);
        for i in 0..2 {
            for j in 0..2 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (gram[[i, j]] - want).abs() <= 1.0e-12,
                    "QᵀQ != I at ({i},{j})"
                );
            }
        }
        let recon = q.dot(&r);
        for i in 0..3 {
            for j in 0..2 {
                assert!(
                    (recon[[i, j]] - a[[i, j]]).abs() <= 1.0e-12,
                    "QR != A at ({i},{j})"
                );
            }
        }
    }
}

#[cfg(test)]
mod matrix_log_tests {
    use super::{matrix_exp, orthonormal_completion, skew_log_orthogonal};
    use ndarray::Array2;

    /// `exp(skew_log_orthogonal(V)) = V` for a block-diagonal rotation built
    /// from two planes — including one with angle θ > π/2, which an
    /// `arcsin`-only scheme (no `cos θ` disambiguation) would get wrong.
    #[test]
    fn log_then_exp_recovers_rotation() {
        // 5×5 orthogonal: rotation by 2.3 rad in (0,1), by 0.4 rad in (2,3),
        // identity on axis 4.
        let mut v = Array2::<f64>::zeros((5, 5));
        let (c0, s0) = (2.3_f64.cos(), 2.3_f64.sin());
        let (c1, s1) = (0.4_f64.cos(), 0.4_f64.sin());
        v[[0, 0]] = c0;
        v[[0, 1]] = -s0;
        v[[1, 0]] = s0;
        v[[1, 1]] = c0;
        v[[2, 2]] = c1;
        v[[2, 3]] = -s1;
        v[[3, 2]] = s1;
        v[[3, 3]] = c1;
        v[[4, 4]] = 1.0;
        let s = skew_log_orthogonal(&v).expect("log of rotation");
        // S must be skew.
        for i in 0..5 {
            for j in 0..5 {
                assert!(
                    (s[[i, j]] + s[[j, i]]).abs() < 1e-12,
                    "log not skew at ({i},{j})"
                );
            }
        }
        let back = matrix_exp(&s).expect("exp of skew");
        let mut worst = 0.0_f64;
        for i in 0..5 {
            for j in 0..5 {
                worst = worst.max((back[[i, j]] - v[[i, j]]).abs());
            }
        }
        assert!(worst < 1e-10, "exp∘log != id for rotation: {worst:.3e}");
    }

    /// A rotation by exactly π (eigenvalue −1) is the cut locus: the logarithm
    /// is not single-valued and must be refused, not silently dropped.
    #[test]
    fn log_refuses_pi_rotation() {
        // Rotation by π in the (0,1) plane: diag block [[-1,0],[0,-1]].
        let mut v = Array2::<f64>::zeros((3, 3));
        v[[0, 0]] = -1.0;
        v[[1, 1]] = -1.0;
        v[[2, 2]] = 1.0;
        assert!(
            skew_log_orthogonal(&v).is_err(),
            "π rotation must be refused as the cut locus"
        );
    }

    /// Completing an `m×p` orthonormal block must yield an `SO(m)` matrix whose
    /// first `p` columns are the input, and a square (`p==m`) input must be
    /// returned untouched (never sign-flipped).
    #[test]
    fn completion_is_orthogonal_and_preserves_input() {
        // 4×2 orthonormal block.
        let mut cols = Array2::<f64>::zeros((4, 2));
        cols[[0, 0]] = 1.0;
        cols[[1, 1]] = 1.0;
        let full = orthonormal_completion(&cols);
        let gram = full.t().dot(&full);
        for i in 0..4 {
            for j in 0..4 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((gram[[i, j]] - want).abs() < 1e-12, "not orthogonal");
            }
        }
        for j in 0..2 {
            for i in 0..4 {
                assert!(
                    (full[[i, j]] - cols[[i, j]]).abs() < 1e-14,
                    "input column changed"
                );
            }
        }
        // Square input with det −1 must be returned verbatim (no flip).
        let mut sq = Array2::<f64>::zeros((2, 2));
        sq[[0, 0]] = 1.0;
        sq[[1, 1]] = -1.0; // det = −1
        let out = orthonormal_completion(&sq);
        assert!(
            (out[[1, 1]] + 1.0).abs() < 1e-14,
            "square input was modified"
        );
    }
}

#[cfg(test)]
mod jacobi_tests {
    use super::{GeometryError, symmetric_eigen};
    use ndarray::Array2;

    /// A large-norm SPD matrix has off-diagonal residuals after
    /// diagonalization that scale with `||A||_F`, so they sit far above the
    /// old *absolute* `1e-13` cutoff even when the decomposition is, in fact,
    /// fully converged. The relative threshold (`1e-13 * ||A||_F`) recognizes
    /// convergence here and returns the correct spectrum instead of grinding
    /// through `max_iter` sweeps and silently returning a partial diagonal.
    #[test]
    fn symmetric_eigen_converges_on_large_norm_spd() {
        // Q diag(1e8, 2e8, 3e8) Qᵀ for an orthogonal Q built from a planar
        // rotation in the (0,1) plane; eigenvalues are huge so the matrix
        // norm is ~1e8 and any absolute 1e-13 off-diagonal test is hopeless.
        let theta = 0.7_f64;
        let (c, s) = (theta.cos(), theta.sin());
        let mut q = Array2::<f64>::eye(3);
        q[[0, 0]] = c;
        q[[0, 1]] = -s;
        q[[1, 0]] = s;
        q[[1, 1]] = c;
        let lambda = [1.0e8_f64, 2.0e8, 3.0e8];
        let mut diag = Array2::<f64>::zeros((3, 3));
        for i in 0..3 {
            diag[[i, i]] = lambda[i];
        }
        let a = q.dot(&diag).dot(&q.t());

        let (evals, evecs) = symmetric_eigen(&a).expect("large-norm SPD must converge");
        let mut sorted: Vec<f64> = evals.to_vec();
        sorted.sort_by(|x, y| x.partial_cmp(y).unwrap());
        // Bound source: `JACOBI_REL_TOL = 1.0e-13`, the solver's OWN convergence
        // gate (largest off-diagonal ≤ 1e-13·‖A‖_F), relaxed 10× to 1e-12
        // relative for the eigenvalue roundoff floor ε·‖A‖ ≈ 8e-8 absolute here
        // (≈ 8e-16 relative). The old `1.0e-6 * want` was ±100..±300 ABSOLUTE,
        // six orders above the gate, so it could not make the distinction this
        // test's doc comment claims to make: real convergence versus grinding
        // through `max_iter` and silently returning a partial diagonal.
        for (got, want) in sorted.iter().zip(lambda.iter()) {
            assert!(
                (got - want).abs() <= 1.0e-12 * want,
                "eigenvalue mismatch: got {got}, want {want}"
            );
        }
        // V diag(evals) Vᵀ must reconstruct A (relative to its scale).
        let mut diag_e = Array2::<f64>::zeros((3, 3));
        for i in 0..3 {
            diag_e[[i, i]] = evals[i];
        }
        let recon = evecs.dot(&diag_e).dot(&evecs.t());
        // Bound source: as above -- 10× the solver's own
        // `JACOBI_REL_TOL = 1.0e-13`, times the matrix scale 3.0e8. The realized
        // reconstruction error is the orthogonal-similarity roundoff
        // ε·‖A‖ ≈ 1e-7 absolute, so 1e-12·3e8 = 3e-4 keeps ~3 orders of
        // headroom. The old `1.0e-6 * 3.0e8` was ±300 ABSOLUTE on entries of
        // size ~2e8: a 1.5e-6 relative check dressed up as a precision test.
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (recon[[i, j]] - a[[i, j]]).abs() <= 1.0e-12 * 3.0e8,
                    "reconstruction mismatch at ({i},{j})"
                );
            }
        }
    }

    /// A clustered/degenerate spectrum (two coincident eigenvalues) must still
    /// converge and reproduce the multiplicity. This guards against the
    /// relative threshold being so tight that ordinary near-degenerate SPD
    /// inputs trip the new non-convergence error.
    #[test]
    fn symmetric_eigen_handles_clustered_spectrum() {
        // diag(5, 5, 1) rotated in the (0,2) plane; the degenerate pair stays
        // degenerate under rotation.
        let theta = 0.4_f64;
        let (c, s) = (theta.cos(), theta.sin());
        let mut q = Array2::<f64>::eye(3);
        q[[0, 0]] = c;
        q[[0, 2]] = -s;
        q[[2, 0]] = s;
        q[[2, 2]] = c;
        let lambda = [5.0_f64, 5.0, 1.0];
        let mut diag = Array2::<f64>::zeros((3, 3));
        for i in 0..3 {
            diag[[i, i]] = lambda[i];
        }
        let a = q.dot(&diag).dot(&q.t());

        let (evals, evecs) = symmetric_eigen(&a).expect("clustered SPD must converge");
        let mut sorted: Vec<f64> = evals.to_vec();
        sorted.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((sorted[0] - 1.0).abs() <= 1.0e-12);
        assert!((sorted[1] - 5.0).abs() <= 1.0e-12);
        assert!((sorted[2] - 5.0).abs() <= 1.0e-12);
        // Eigenvectors must remain orthonormal even across the degenerate pair.
        let gram = evecs.t().dot(&evecs);
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (gram[[i, j]] - want).abs() <= 1.0e-12,
                    "eigenvectors not orthonormal at ({i},{j})"
                );
            }
        }
    }

    /// Non-convergence must now surface as `GeometryError::Singular` instead
    /// of a silently-returned partial diagonal. A symmetric input carrying a
    /// non-finite off-diagonal can never drive the largest off-diagonal
    /// magnitude below `1e-13 * ||A||_F` (the norm itself is non-finite), so
    /// the sweep exhausts `max_iter` and the solver must error rather than
    /// hand back the un-diagonalized matrix's diagonal.
    #[test]
    fn jacobi_errors_on_non_convergence() {
        let mut a = Array2::<f64>::eye(3);
        a[[0, 1]] = f64::NAN;
        a[[1, 0]] = f64::NAN;
        match symmetric_eigen(&a) {
            Err(GeometryError::Singular(_)) => {}
            other => panic!("expected Singular non-convergence error, got {other:?}"),
        }
    }
}
