//! Payload rendering and I/O helpers: fitted-model summary HTML/repr rendering,
//! and survival-surface interpolation plus CSV streaming.
//!
//! Re-exported at the crate root under their flat names so the entrypoint
//! fragments keep resolving `summary_render::…` and `survival_surface_io::…`.

pub(crate) mod summary_render;

pub(crate) mod survival_surface_io;
