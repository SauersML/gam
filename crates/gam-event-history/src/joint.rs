//! The joint latent-signature event model (#2961).
//!
//! The design is one continuous-time latent state with positive signature
//! contributions, genetics-dependent trajectories, learned disease-associated
//! transitions and marginally anchored posterior-predictive risks
//! (`docs/latent-signatures.md`). The production path is: fit a cohort,
//! condition on a new history, forecast, save and reload. gam-cli, gam-pyffi
//! and gamfit call that path.
//!
//! Only rank zero, the model without signatures, is implemented, and it is
//! exact. Every mark's intensity is then a constant rate and the reference
//! normaliser is identically one, so the rates have a closed-form Gamma
//! posterior under the empirical-Bayes exponential prior. Forecasts average
//! that posterior; they never insert a fitted rate.

mod constant_rate_inference;
mod data;
mod law;
mod model;

pub use data::{EventTable, JointTables, SubjectTable};
pub use model::{ConditionedJointModel, JointEventModel, JointForecast, fit_joint_event_model};
