//! Second derivatives of the REML/LAML criterion over `θ = (ρ, ψ)`.
//!
//! - [`assembly`]: the outer Hessian ([`compute_outer_hessian`]).
//! - [`kkt`]: the derivatives of the KKT-residual correction the cost carries.

use super::*;

mod assembly;
mod kkt;

pub(crate) use assembly::*;
pub(crate) use kkt::*;

// ═══════════════════════════════════════════════════════════════════════════
//  Extended Fellner–Schall (EFS) update for all hyperparameters
