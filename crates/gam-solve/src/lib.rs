//! Penalized fits and the search for their smoothing parameters.

pub mod active_set;
pub mod constrained_gaussian_reml;
pub mod constrained_posterior;
pub mod cone_reduction;
pub mod estimate;
pub mod evidence;
pub mod exact_jet_objective;
pub mod gaussian_reml;
pub mod gaussian_reml_multi_penalty;
pub mod inference;
pub mod line_average;
pub mod strength_average;
pub mod mixture_link;
pub mod model_types;
mod penalty_directions;
pub mod penalty_invariance;
pub mod pirls;
pub mod progress_log;
pub mod psis;
pub mod quadrature;
pub mod rho_prior_eval;
pub mod residual_cascade;
pub mod rho_optimizer;
pub(crate) use gam_problem::bail_invalid_estim;
pub mod seeding;
pub mod segmented_gaussian_reml;
