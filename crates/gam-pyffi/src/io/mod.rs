//! Payload rendering and I/O helpers: fitted-model summary HTML/repr rendering,
//! survival predictions as Python dicts, and survival-surface interpolation plus
//! CSV streaming.
//!
//! Re-exported at the crate root under their flat names so the entrypoint
//! fragments keep resolving `summary_render::…`, `survival_prediction::…`,
//! and `survival_surface_io::…`.

pub(crate) mod summary_render;

pub(crate) mod survival_prediction;

pub(crate) mod survival_surface_io;
