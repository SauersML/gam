//! Derivatives of the REML/LAML criterion over `θ = (ρ, ψ)`.
//!
//! - [`gradient`]: the first-order data of every coordinate ([`OuterFirstOrder`]) and the
//!   log-determinant rates of the gradient.
//! - [`assembly`]: the outer Hessian ([`compute_outer_hessian`]).
//! - [`cone`]: the derivatives of the constrained Laplace term.
//! - [`face`]: what a mode's active constraint rows add where they move.
//! - [`kkt`]: the derivatives of the KKT-residual correction the cost carries.

use super::*;

mod assembly;
mod cone;
mod face;
mod gradient;
mod kkt;

pub(crate) use assembly::*;
pub(crate) use cone::*;
pub(crate) use face::*;
pub(crate) use gradient::*;
pub(crate) use kkt::*;

// ═══════════════════════════════════════════════════════════════════════════
//  Extended Fellner–Schall (EFS) update for all hyperparameters
