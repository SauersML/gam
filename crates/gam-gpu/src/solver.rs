//! Dense Cholesky factorization with cuSOLVER, and the context it runs in.

use crate::device_runtime::{GpuRuntime, cuda_context_for};
use crate::driver::{from_col_major, to_col_major};
use cudarc::cusolver::{DnHandle, sys as cusolver_sys};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtrMut};
use ndarray::{Array2, ArrayView2};
use std::sync::Arc;

/// The lower Cholesky factor of `matrix`, computed on device `ordinal`.
pub(crate) fn cholesky_lower_on_ordinal(
    ordinal: usize,
    matrix: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    let (p, columns) = matrix.dim();
    if p == 0 || p != columns {
        return Err("Cholesky factorization dimension mismatch".to_string());
    }
    let (_, stream) = context_and_stream_for(ordinal)?;
    let solver = DnHandle::new(stream.clone()).map_err(|e| format!("cusolver init: {e}"))?;
    let mut a = stream
        .clone_htod(&*to_col_major(&matrix))
        .map_err(|e| format!("cuda H2D: {e}"))?;
    let info = potrf_info_in_place(&solver, &stream, p, &mut a)?;
    if info != 0 {
        return Err(format!("cusolverDnDpotrf returned info={info}"));
    }
    let factor = stream
        .clone_dtoh(&a)
        .map_err(|e| format!("download Cholesky factor: {e}"))?;
    let mut lower = from_col_major(&factor, p, p).ok_or("factor layout conversion failed")?;
    for row in 0..p {
        for col in (row + 1)..p {
            lower[[row, col]] = 0.0;
        }
    }
    Ok(lower)
}

/// Replaces the `p×p` column-major matrix `a` by its lower Cholesky factor.
///
/// Returns cuSOLVER's `info`: 0 when `a` holds the factor, `k > 0` when the
/// leading minor of order `k` is not positive definite. That is a verdict about
/// the matrix, so it is no `Err`; a failed allocation, launch or transfer and an
/// argument the library rejects are.
pub(crate) fn potrf_info_in_place(
    solver: &DnHandle,
    stream: &Arc<CudaStream>,
    p: usize,
    a: &mut CudaSlice<f64>,
) -> Result<i32, String> {
    let order = i32::try_from(p).map_err(|_| format!("CUDA dimension {p} exceeds i32"))?;
    let lower = cusolver_sys::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER;
    let mut info = stream
        .alloc_zeros::<i32>(1)
        .map_err(|e| format!("cuda alloc potrf info: {e}"))?;
    {
        let (a_ptr, _a_rec) = a.device_ptr_mut(stream);
        let a_ptr = a_ptr as *mut f64;
        let mut lwork = 0_i32;
        // SAFETY: `a` is a live p×p column-major f64 device buffer and `lwork` a
        // host i32. The query reads neither.
        let status = unsafe {
            cusolver_sys::cusolverDnDpotrf_bufferSize(solver.cu(), lower, order, a_ptr, order, &mut lwork)
        };
        check_cusolver(status, "cusolverDnDpotrf_bufferSize")?;
        let cells = usize::try_from(lwork).map_err(|_| "negative potrf lwork".to_string())?;
        let mut workspace = stream
            .alloc_zeros::<f64>(cells.max(1))
            .map_err(|e| format!("cuda alloc potrf workspace: {e}"))?;
        let (work_ptr, _work_rec) = workspace.device_ptr_mut(stream);
        let (info_ptr, _info_rec) = info.device_ptr_mut(stream);
        // SAFETY: `a` is as above, the workspace has the size the library asked
        // for, and `info` is one i32 on the device. All outlive the call.
        let status = unsafe {
            cusolver_sys::cusolverDnDpotrf(
                solver.cu(),
                lower,
                order,
                a_ptr,
                order,
                work_ptr as *mut f64,
                lwork,
                info_ptr as *mut i32,
            )
        };
        check_cusolver(status, "cusolverDnDpotrf")?;
    }
    let info = stream
        .clone_dtoh(&info)
        .map_err(|e| format!("download potrf info: {e}"))?[0];
    if info < 0 {
        return Err(format!(
            "cusolverDnDpotrf rejected argument {} (info={info})",
            info.unsigned_abs()
        ));
    }
    Ok(info)
}

/// The cached context of the selected device, bound to this thread, and a new
/// stream on it. Every CUDA client of the process shares that one context.
pub fn context_and_stream() -> Result<(Arc<CudaContext>, Arc<CudaStream>), String> {
    let runtime =
        GpuRuntime::require().map_err(|error| format!("cuda runtime unavailable: {error}"))?;
    context_and_stream_for(runtime.selected_device().ordinal)
}

fn context_and_stream_for(ordinal: usize) -> Result<(Arc<CudaContext>, Arc<CudaStream>), String> {
    let ctx = cuda_context_for(ordinal)
        .ok_or_else(|| format!("cuda context for ordinal {ordinal} unavailable"))?;
    ctx.bind_to_thread()
        .map_err(|e| format!("cuda context bind_to_thread: {e}"))?;
    let stream = ctx.new_stream().map_err(|e| format!("cuda stream: {e}"))?;
    Ok((ctx, stream))
}

fn check_cusolver(status: cusolver_sys::cusolverStatus_t, label: &str) -> Result<(), String> {
    if status == cusolver_sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(format!("{label} failed with {status:?}"))
    }
}
