//! P-IRLS on a CUDA device: the loop and its kernels ([`pirls_gpu`]) and the host side that admits a fit to them
//! and certifies their result (`pirls_dispatch`). The row kernels live in [`crate::gpu_kernels::pirls_row`].

#[cfg(target_os = "linux")]
pub(crate) mod pirls_dispatch;
pub mod pirls_gpu;
