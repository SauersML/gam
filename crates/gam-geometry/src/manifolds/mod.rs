//! One module per manifold family: its embedding, tangent projection, exponential, logarithm and
//! metric. The trait they implement and the [`ManifoldSpec`](crate::manifold::ManifoldSpec) that
//! builds them are in [`crate::manifold`].

pub mod circle;
/// Axioms every [`RiemannianManifold`](crate::manifold::RiemannianManifold) must satisfy, checked
/// for each [`ManifoldSpec`](crate::manifold::ManifoldSpec) in one inventory.
#[cfg(test)]
mod conformance_tests;
pub mod constant_curvature;
/// How near the antipodal fold the box for κ may end (#2687).
#[cfg(test)]
mod constant_curvature_antipodal_resolution_tests;
/// Independent-oracle checks for the κ-stereographic family.
#[cfg(test)]
mod constant_curvature_conformance_tests;
pub mod euclidean;
pub mod grassmann;
pub mod product;
pub mod simplex;
pub mod spd;
pub mod sphere;
pub mod stiefel;
pub mod torus;

pub use circle::CircleManifold;
pub use constant_curvature::{ConstantCurvature, distance_kappa_jet};
pub use euclidean::EuclideanManifold;
pub use grassmann::GrassmannManifold;
pub use product::ProductManifold;
pub use spd::SpdManifold;
pub use sphere::SphereManifold;
pub use stiefel::StiefelManifold;
pub use torus::TorusManifold;
