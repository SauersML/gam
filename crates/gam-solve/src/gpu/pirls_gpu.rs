//! CUDA kernels and host drivers of the device P-IRLS loop, and the device `XᵀWX`.
//!
//! [`solve_pirls_on_device`] runs Newton's method with every row operation, `XᵀWX` and Cholesky factorization
//! on the device. `pirls_dispatch` decides which fits come here and certifies what comes back.

#[cfg(target_os = "linux")]
use crate::gpu_kernels::pirls_row::PirlsRowModel;
use ndarray::{Array2, ArrayView1, ArrayView2};

/// The rows of one fit on the device.
#[cfg(target_os = "linux")]
pub struct PirlsGpuSharedData {
    pub(crate) ctx: std::sync::Arc<cudarc::driver::CudaContext>,
    pub(crate) n: usize,
    pub(crate) p: usize,
    /// `n*p` f64 column-major **original** design matrix `X_original`,
    /// device-resident. Never the pre-multiplied `X·Qs` form.
    pub(crate) x_original_dev: cudarc::driver::CudaSlice<f64>,
    /// Response vector `y`, length `n`, device-resident.
    pub(crate) y_dev: cudarc::driver::CudaSlice<f64>,
    /// Prior weights, length `n`, device-resident.
    pub(crate) prior_w_dev: cudarc::driver::CudaSlice<f64>,
    /// Observation offset, length `n`, device-resident.
    pub(crate) offset_dev: cudarc::driver::CudaSlice<f64>,
}

/// One CUDA stream, its cuBLAS and cuSOLVER handles, and the coefficient-space buffers every Newton step reuses.
///
/// When `p < FUSED_XTWX_P_THRESHOLD`, the workspace skips the `n×p` `wx_dev`
/// temporary entirely and routes through the fused `xtwx_lower` + `xtscore`
/// kernels instead. `wx_dev` is `Some` only for the large-p fallback path
/// where `ddgmm + gemm` beats the fused kernel.
#[cfg(target_os = "linux")]
pub struct SigmaPirlsGpuWorkspace {
    pub(crate) stream: std::sync::Arc<cudarc::driver::CudaStream>,
    pub(crate) blas: cudarc::cublas::CudaBlas,
    pub(crate) solver: cudarc::cusolver::DnHandle,
    /// `None` when `p < FUSED_XTWX_P_THRESHOLD` (fused path). `Some` for the
    /// large-p fallback where the `ddgmm + dgemm` route is faster.
    pub(crate) wx_dev: Option<cudarc::driver::CudaSlice<f64>>,
    /// `X_originalᵀ W X_original` (p×p) — intermediate before Qs projection.
    pub(crate) xtwx_dev: cudarc::driver::CudaSlice<f64>,
    pub(crate) h_dev: cudarc::driver::CudaSlice<f64>,
    pub(crate) rhs_dev: cudarc::driver::CudaSlice<f64>,
    /// `S_λ` (p×p), uploaded once per solve.
    pub(crate) penalty_dev: cudarc::driver::CudaSlice<f64>,
    /// Reparameterisation matrix `Qs` (p×p, column-major), uploaded once per
    /// ρ / σ point. Identity when no reparameterisation is active. Used to
    /// project `A = X_originalᵀ W X_original` into the transformed frame:
    /// `H = Qsᵀ A Qs + S`.
    pub(crate) qs_dev: cudarc::driver::CudaSlice<f64>,
    /// Scratch p×p buffer for the two-step `Qsᵀ A Qs` accumulation:
    /// first `tmp = A Qs`, then `H = Qsᵀ tmp`.
    pub(crate) qs_tmp_dev: cudarc::driver::CudaSlice<f64>,
    /// p-vector: `beta_orig = Qs · β` computed before each `eta = X · beta_orig`.
    pub(crate) beta_orig_dev: cudarc::driver::CudaSlice<f64>,
    /// p-vector scratch used for `Qs · direction` when forming `xd = X · (Qs · δ)`.
    pub(crate) dir_orig_dev: cudarc::driver::CudaSlice<f64>,
    /// Pre-allocated cuSOLVER POTRF workspace buffer. Sized once at
    /// construction via `potrf_query_lwork`; reused every Newton step.
    pub(crate) potrf_work_dev: cudarc::driver::CudaSlice<f64>,
    /// Number of f64 elements in `potrf_work_dev`, stored as i32 to match
    /// the cuSOLVER API signature for cusolverDnDpotrf.
    pub(crate) potrf_lwork: i32,
    /// Deferred POTRF info scalar. Stays device-resident across all PIRLS
    /// Newton steps; read once per step, after the solve.
    pub(crate) potrf_info_dev: cudarc::driver::CudaSlice<i32>,
    /// Deferred POTRS info scalar. Mirrors the POTRF discipline.
    pub(crate) potrs_info_dev: cudarc::driver::CudaSlice<i32>,
    pub(crate) p: usize,
}

#[cfg(target_os = "linux")]
pub(crate) mod cuda {
    use super::{PirlsGpuSharedData, SigmaPirlsGpuWorkspace};
    use crate::gpu_kernels::pirls_row::{
        ALPHA_LADDER_LEN, AlphaLadderDevBuffers, PirlsRowBackend, PirlsRowModel, SolveRowBuffers,
        launch_alpha_ladder_on_stream, launch_solve_row_on_stream,
    };
    use cudarc::cublas::sys::{
        cublasDdgmm, cublasDgeam, cublasOperation_t, cublasSideMode_t, cublasStatus_t,
    };
    use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, Gemv, GemvConfig};
    use cudarc::cusolver::DnHandle;
    use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
    use gam_gpu::device_cache::PtxModuleCache;
    use gam_gpu::driver::{from_col_major, to_col_major};
    use gam_gpu::solver::{
        check_deferred_potrs_info, context_and_stream, pinned_htod, potrf_in_place_reuse,
        potrf_query_lwork, potrs_in_place_reuse,
    };
    use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

    /// When `p` is below this threshold the workspace uses the fused
    /// `xtwx_lower` + `xtscore` + `symmetrize_lower` kernels and omits the
    /// `n*p` `wx_dev` temporary entirely. For `p >= FUSED_XTWX_P_THRESHOLD`
    /// the existing `ddgmm + dgemm` path is used.
    const FUSED_XTWX_P_THRESHOLD: usize = 256;

    /// NVRTC kernels for the fused path.
    ///
    /// `xtwx_lower`: one thread per lower-tri pair `(j,k)` with `j >= k`;
    /// iterates over `n` rows, writes `A[j + k*p]` (col-major lower triangle).
    ///
    /// `xtscore`: one thread per `j`; writes `s[j] = sum_i score[i]*X[i,j]`.
    ///
    /// `symmetrize_lower`: one thread per strict-lower pair `(j,k)` with
    /// `j > k`; copies `A[k + j*p] = A[j + k*p]` to fill the upper triangle.
    const FUSED_XTWX_PTX_SOURCE: &str = concat!(
        // xtwx_lower: enumerate lower triangle row-by-row.
        // Row j has entries (j,0),(j,1),...,(j,j).
        // Cumulative offset before row j = j*(j+1)/2.
        // Unrank t -> j = floor((sqrt(8t+1)-1)/2), k = t - j*(j+1)/2.
        // Output: A[j + k*p] in col-major for j >= k.
        "extern \"C\" __global__ void xtwx_lower(",
        "const double* __restrict__ X,",
        "const double* __restrict__ w,",
        "double* __restrict__ A,",
        "int n, int p) {",
        "int t=blockIdx.x*blockDim.x+threadIdx.x;",
        "int np=p*(p+1)/2; if(t>=np)return;",
        // j = floor((sqrt(8t+1)-1)/2); clamp for fp rounding
        "int jv=(int)((__dsqrt_rn((double)(8*t+1))-1.0)*0.5);",
        "while((long long)(jv+1)*(jv+2)/2<=t)jv++;",
        "while(jv>0&&(long long)jv*(jv+1)/2>t)jv--;",
        "int kv=t-(int)((long long)jv*(jv+1)/2);",
        "double acc=0.0;",
        "const double*Xj=X+(long long)jv*n;",
        "const double*Xk=X+(long long)kv*n;",
        "for(int i=0;i<n;++i)acc+=w[i]*Xj[i]*Xk[i];",
        // col-major index: A[jv, kv] = A[jv + kv*p]
        "A[jv+(long long)kv*p]=acc;}",
        // xtscore: one thread per output index j
        "extern \"C\" __global__ void xtscore(",
        "const double* __restrict__ X,",
        "const double* __restrict__ score,",
        "double* __restrict__ s,",
        "int n, int p) {",
        "int j=blockIdx.x*blockDim.x+threadIdx.x;",
        "if(j>=p)return;",
        "double acc=0.0;",
        "const double*Xj=X+(long long)j*n;",
        "for(int i=0;i<n;++i)acc+=score[i]*Xj[i];",
        "s[j]=acc;}",
        // symmetrize_lower: strict lower pairs (j,k) with j>k.
        // Enumerate row-by-row: row j=1 has entry (1,0); row j=2 has (2,0),(2,1); etc.
        // Cumulative before row j: j*(j-1)/2.
        // Unrank t -> j = floor((sqrt(8t+1)+1)/2), k = t - j*(j-1)/2.
        "extern \"C\" __global__ void symmetrize_lower(",
        "double* __restrict__ A, int p) {",
        "int ns=p*(p-1)/2;",
        "int t=blockIdx.x*blockDim.x+threadIdx.x;",
        "if(t>=ns)return;",
        // j = floor((sqrt(8t+1)+1)/2); clamp
        "int jv=(int)((__dsqrt_rn((double)(8*t+1))+1.0)*0.5);",
        "while((long long)jv*(jv-1)/2>t)jv--;",
        "while((long long)(jv+1)*jv/2<=t)jv++;",
        "int kv=t-(int)((long long)jv*(jv-1)/2);",
        // A[kv, jv] = A[kv + jv*p] = A[jv + kv*p] (copy lower to upper)
        "A[kv+(long long)jv*p]=A[jv+(long long)kv*p];}",
    );

    static FUSED_XTWX_CACHE: PtxModuleCache = PtxModuleCache::new();

    impl PirlsGpuSharedData {
        pub(crate) fn upload_impl(
            x: ArrayView2<'_, f64>,
            y: ArrayView1<'_, f64>,
            prior_w: ArrayView1<'_, f64>,
            offset: ArrayView1<'_, f64>,
        ) -> Result<Self, String> {
            let (n, p) = x.dim();
            if n == 0 || p == 0 {
                return Err("empty design cannot be uploaded".to_string());
            }
            if y.len() != n || prior_w.len() != n || offset.len() != n {
                return Err(format!(
                    "y/prior_w/offset length mismatch (y={}, w={}, offset={}, n={n})",
                    y.len(),
                    prior_w.len(),
                    offset.len()
                ));
            }
            let (ctx, stream) = context_and_stream()?;
            let x_col = to_col_major(&x);
            let x_original_dev = pinned_htod(&stream, &x_col)?;
            let y_dev = pinned_htod(&stream, y.as_slice().ok_or("y not contiguous")?)?;
            let prior_w_dev =
                pinned_htod(&stream, prior_w.as_slice().ok_or("prior_w not contiguous")?)?;
            let offset_dev =
                pinned_htod(&stream, offset.as_slice().ok_or("offset not contiguous")?)?;
            // Synchronize the upload stream so all buffers are visible to
            // every workspace we hand off to. Workspaces use independent
            // streams; the uploads completed on the bootstrap stream above.
            stream
                .synchronize()
                .map_err(|e| format!("cuda sync after model upload: {e}"))?;
            Ok(Self {
                ctx,
                n,
                p,
                x_original_dev,
                y_dev,
                prior_w_dev,
                offset_dev,
            })
        }
    }

    impl SigmaPirlsGpuWorkspace {
        /// Allocate a workspace bound to a fresh non-default CUDA stream on
        /// the shared context. cuBLAS and cuSOLVER handles are created with
        /// that stream so every kernel issued through them is enqueued on
        /// this workspace's stream, allowing concurrent overlap with peer
        /// workspaces in the stream pool.
        pub(crate) fn allocate_impl(shared: &PirlsGpuSharedData) -> Result<Self, String> {
            let n = shared.n;
            let p = shared.p;
            let stream = shared
                .ctx
                .new_stream()
                .map_err(|e| format!("cuda stream alloc: {e}"))?;
            let blas = CudaBlas::new(stream.clone()).map_err(|e| format!("cublas init: {e}"))?;
            let solver =
                DnHandle::new(stream.clone()).map_err(|e| format!("cusolver init: {e}"))?;
            let np = n.checked_mul(p).ok_or("X size overflow")?;
            let pp = p.checked_mul(p).ok_or("H size overflow")?;
            // Skip the n*p WX scratch when the fused kernels will be used.
            let wx_dev = if p >= FUSED_XTWX_P_THRESHOLD {
                Some(
                    stream
                        .alloc_zeros::<f64>(np)
                        .map_err(|e| format!("cuda alloc WX: {e}"))?,
                )
            } else {
                None
            };
            let xtwx_dev = stream
                .alloc_zeros::<f64>(pp)
                .map_err(|e| format!("cuda alloc XtWX: {e}"))?;
            let h_dev = stream
                .alloc_zeros::<f64>(pp)
                .map_err(|e| format!("cuda alloc H: {e}"))?;
            let rhs_dev = stream
                .alloc_zeros::<f64>(p)
                .map_err(|e| format!("cuda alloc RHS: {e}"))?;
            let penalty_dev = stream
                .alloc_zeros::<f64>(pp)
                .map_err(|e| format!("cuda alloc penalty: {e}"))?;
            // Qs and scratch: p×p identity-initialized and p-vector zeros.
            let mut qs_dev = stream
                .alloc_zeros::<f64>(pp)
                .map_err(|e| format!("cuda alloc Qs: {e}"))?;
            // Initialize Qs to identity: diagonal = 1.0.
            {
                let mut qs_host = vec![0.0_f64; pp];
                for i in 0..p {
                    qs_host[i * p + i] = 1.0;
                }
                stream
                    .memcpy_htod(&qs_host, &mut qs_dev)
                    .map_err(|e| format!("init Qs identity: {e}"))?;
            }
            let qs_tmp_dev = stream
                .alloc_zeros::<f64>(pp)
                .map_err(|e| format!("cuda alloc Qs tmp: {e}"))?;
            let beta_orig_dev = stream
                .alloc_zeros::<f64>(p)
                .map_err(|e| format!("cuda alloc beta_orig: {e}"))?;
            let dir_orig_dev = stream
                .alloc_zeros::<f64>(p)
                .map_err(|e| format!("cuda alloc dir_orig: {e}"))?;
            // Query the POTRF workspace size once using the actual p so we
            // can size the persistent buffer. This is the only buffer-size
            // query in the hot path — every Newton step reuses it.
            let potrf_lwork_usize = potrf_query_lwork(&solver, &stream, p)?;
            let potrf_lwork = i32::try_from(potrf_lwork_usize)
                .map_err(|_| format!("potrf lwork {potrf_lwork_usize} exceeds i32"))?;
            // Allocate at least 1 element so the device pointer is always
            // valid; cuSOLVER accepts a zero-length workspace when lwork==0.
            let alloc_len = potrf_lwork_usize.max(1);
            let potrf_work_dev = stream
                .alloc_zeros::<f64>(alloc_len)
                .map_err(|e| format!("cuda alloc potrf workspace: {e}"))?;
            let potrf_info_dev = stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| format!("cuda alloc potrf info: {e}"))?;
            let potrs_info_dev = stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| format!("cuda alloc potrs info: {e}"))?;
            Ok(Self {
                stream,
                blas,
                solver,
                wx_dev,
                xtwx_dev,
                h_dev,
                rhs_dev,
                penalty_dev,
                qs_dev,
                qs_tmp_dev,
                beta_orig_dev,
                dir_orig_dev,
                potrf_work_dev,
                potrf_lwork,
                potrf_info_dev,
                potrs_info_dev,
                p,
            })
        }
    }

    /// Upload a new `Qs` matrix (p×p, row-major host) to `ws.qs_dev`.
    /// A workspace starts with the identity, so a solve without a
    /// reparameterisation uploads nothing.
    pub(super) fn upload_qs(
        ws: &mut SigmaPirlsGpuWorkspace,
        qs: ArrayView2<'_, f64>,
    ) -> Result<(), String> {
        let p = ws.p;
        if qs.dim() != (p, p) {
            return Err(format!("upload_qs: Qs shape {:?} != ({p},{p})", qs.dim()));
        }
        let qs_col = to_col_major(&qs);
        ws.stream
            .memcpy_htod(qs_col.as_ref(), &mut ws.qs_dev)
            .map_err(|e| format!("upload Qs: {e}"))
    }

    pub(super) fn weighted_crossprod(
        x: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let (_, stream) = context_and_stream()?;
        let (n, p) = validate_design(x, weights)?;
        let blas = CudaBlas::new(stream.clone()).map_err(|e| format!("cublas init: {e}"))?;
        let x_col = to_col_major(&x);
        let x_dev = pinned_htod(&stream, &x_col)?;
        let w_dev = pinned_htod(
            &stream,
            weights.as_slice().ok_or("weights must be contiguous")?,
        )?;
        let mut wx_dev = stream
            .alloc_zeros::<f64>(n.checked_mul(p).ok_or("X size overflow")?)
            .map_err(|e| format!("cuda alloc WX: {e}"))?;
        left_scale_rows(&blas, &stream, n, p, &x_dev, &w_dev, &mut wx_dev)?;
        let mut h_dev = stream
            .alloc_zeros::<f64>(p.checked_mul(p).ok_or("H size overflow")?)
            .map_err(|e| format!("cuda alloc H: {e}"))?;
        gemm(
            &blas,
            cublasOperation_t::CUBLAS_OP_T,
            p,
            p,
            n,
            &x_dev,
            &wx_dev,
            &mut h_dev,
        )?;
        let h_col = stream
            .clone_dtoh(&h_dev)
            .map_err(|e| format!("download H: {e}"))?;
        from_col_major(&h_col, p, p).ok_or_else(|| "H layout conversion failed".to_string())
    }

    fn validate_design(
        x: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<(usize, usize), String> {
        let (n, p) = x.dim();
        if weights.len() != n {
            return Err(format!(
                "weights length {} does not match rows {n}",
                weights.len()
            ));
        }
        if n == 0 || p == 0 {
            return Err("empty design cannot be solved on CUDA".to_string());
        }
        Ok((n, p))
    }

    /// `WX = diag(w)·X` for the column-major `n×p` design.
    fn left_scale_rows(
        blas: &CudaBlas,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        n: usize,
        p: usize,
        x_dev: &CudaSlice<f64>,
        w_dev: &CudaSlice<f64>,
        wx_dev: &mut CudaSlice<f64>,
    ) -> Result<(), String> {
        let n_i = to_i32(n)?;
        let p_i = to_i32(p)?;
        let handle = *blas.handle();
        let (x_ptr, _x_record) = x_dev.device_ptr(stream);
        let (w_ptr, _w_record) = w_dev.device_ptr(stream);
        let (wx_ptr, _wx_record) = wx_dev.device_ptr_mut(stream);
        // SAFETY: FFI call into cuBLAS; pointers come from live CudaSlice
        // device buffers; x is n*p col-major (lda = n), w is length n
        // (stride 1), wx is n*p output (lda = n).
        let status = unsafe {
            cublasDdgmm(
                handle,
                cublasSideMode_t::CUBLAS_SIDE_LEFT,
                n_i,
                p_i,
                x_ptr as *const f64,
                n_i,
                w_ptr as *const f64,
                1,
                wx_ptr as *mut f64,
                n_i,
            )
        };
        if status == cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(format!("cublasDdgmm failed with {status:?}"))
        }
    }

    /// `C = op(A)·B` for column-major device matrices, with `C` `m×n` and `B` `k×n`.
    fn gemm(
        blas: &CudaBlas,
        transa: cublasOperation_t,
        m: usize,
        n: usize,
        k: usize,
        a: &CudaSlice<f64>,
        b: &CudaSlice<f64>,
        c: &mut CudaSlice<f64>,
    ) -> Result<(), String> {
        let (m, n, k) = (to_i32(m)?, to_i32(n)?, to_i32(k)?);
        let lda = if matches!(transa, cublasOperation_t::CUBLAS_OP_N) {
            m
        } else {
            k
        };
        let cfg = GemmConfig::<f64> {
            transa,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m,
            n,
            k,
            alpha: 1.0,
            lda,
            ldb: k,
            beta: 0.0,
            ldc: m,
        };
        // SAFETY: every caller passes buffers of exactly m·k, k·n and m·n elements in column-major order.
        unsafe { blas.gemm(cfg, a, b, c) }.map_err(|e| format!("cublas dgemm: {e}"))
    }

    // In-place `a := a + b` for two `p*p` column-major device buffers via
    // cublasDgeam. The C API explicitly permits `C = A` (output aliasing the
    // first input), but Rust's borrow checker cannot prove that — every
    // caller historically passed `&ws.h_dev, &ws.penalty_dev, &mut ws.h_dev`
    // and ran into E0502. Forcing the in-place semantics into the wrapper
    // signature makes the contract explicit and removes the aliasing-borrow
    // class of errors at the call sites.
    fn geam_add_inplace(
        blas: &CudaBlas,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        p: usize,
        a: &mut CudaSlice<f64>,
        b: &CudaSlice<f64>,
    ) -> Result<(), String> {
        let p_i = to_i32(p)?;
        let alpha = 1.0_f64;
        let beta = 1.0_f64;
        let handle = *blas.handle();
        let (b_ptr, _b_record) = b.device_ptr(stream);
        let (a_ptr, _a_record) = a.device_ptr_mut(stream);
        // cublasDgeam with C == A is allowed and computes `A := alpha*A + beta*B`.
        let out_ptr = a_ptr;
        // SAFETY: FFI call into cuBLAS geam; a, b, out are live p*p device buffers in column-major
        // with leading dim p_i, scalars live on host stack, handle is valid.
        let status = unsafe {
            cublasDgeam(
                handle,
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_N,
                p_i,
                p_i,
                &alpha,
                a_ptr as *const f64,
                p_i,
                &beta,
                b_ptr as *const f64,
                p_i,
                out_ptr as *mut f64,
                p_i,
            )
        };
        if status == cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(format!("cublasDgeam failed with {status:?}"))
        }
    }

    /// Launch the `xtwx_lower` kernel: one thread per lower-tri pair `(j,k)`,
    /// iterates over all `n` rows and writes `A[j + k*p]` (col-major lower
    /// triangle of `XᵀWX`). Call `launch_symmetrize_lower` afterwards.
    fn launch_xtwx_lower(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        ctx: &std::sync::Arc<cudarc::driver::CudaContext>,
        n: usize,
        p: usize,
        x_dev: &CudaSlice<f64>,
        w_dev: &CudaSlice<f64>,
        a_dev: &mut CudaSlice<f64>,
    ) -> Result<(), String> {
        let module = FUSED_XTWX_CACHE
            .get_or_compile(ctx, "fused_xtwx", FUSED_XTWX_PTX_SOURCE)
            .map_err(|e| format!("fused_xtwx module: {e}"))?;
        let func = module
            .load_function("xtwx_lower")
            .map_err(|e| format!("load xtwx_lower: {e}"))?;
        let n_i = to_i32(n)?;
        let p_i = to_i32(p)?;
        let num_pairs = p * (p + 1) / 2;
        let num_pairs_u32 = u32::try_from(num_pairs)
            .map_err(|_| format!("xtwx_lower: num_pairs {num_pairs} > u32"))?;
        const BLOCK: u32 = 256;
        let grid = num_pairs_u32.div_ceil(BLOCK).max(1);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder.arg(x_dev);
        builder.arg(w_dev);
        builder.arg(a_dev);
        builder.arg(&n_i);
        builder.arg(&p_i);
        // SAFETY: x_dev is n*p col-major f64; w_dev is length n; a_dev is p*p;
        // num_pairs threads each write one lower-tri entry A[j + k*p].
        unsafe { builder.launch(cfg) }.map_err(|e| format!("xtwx_lower launch: {e}"))?;
        Ok(())
    }

    /// Launch the `xtscore` kernel: one thread per output index `j`,
    /// iterates over `n` rows and writes `s[j] = sum_i score[i]*X[i,j]`.
    fn launch_xtscore(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        ctx: &std::sync::Arc<cudarc::driver::CudaContext>,
        n: usize,
        p: usize,
        x_dev: &CudaSlice<f64>,
        score_dev: &CudaSlice<f64>,
        s_dev: &mut CudaSlice<f64>,
    ) -> Result<(), String> {
        let module = FUSED_XTWX_CACHE
            .get_or_compile(ctx, "fused_xtwx", FUSED_XTWX_PTX_SOURCE)
            .map_err(|e| format!("fused_xtwx module (xtscore): {e}"))?;
        let func = module
            .load_function("xtscore")
            .map_err(|e| format!("load xtscore: {e}"))?;
        let n_i = to_i32(n)?;
        let p_i = to_i32(p)?;
        let p_u32 = u32::try_from(p).map_err(|_| format!("xtscore: p {p} > u32"))?;
        const BLOCK: u32 = 256;
        let grid = p_u32.div_ceil(BLOCK).max(1);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder.arg(x_dev);
        builder.arg(score_dev);
        builder.arg(s_dev);
        builder.arg(&n_i);
        builder.arg(&p_i);
        // SAFETY: x_dev is n*p col-major f64; score_dev is length n; s_dev is length p;
        // p threads each write one output entry s[j].
        unsafe { builder.launch(cfg) }.map_err(|e| format!("xtscore launch: {e}"))?;
        Ok(())
    }

    /// Launch the `symmetrize_lower` kernel: one thread per strict lower-tri
    /// pair `(j,k)` with `j > k`; copies `A[k + j*p] = A[j + k*p]` to fill
    /// the upper triangle from the lower triangle populated by `xtwx_lower`.
    fn launch_symmetrize_lower(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        ctx: &std::sync::Arc<cudarc::driver::CudaContext>,
        p: usize,
        a_dev: &mut CudaSlice<f64>,
    ) -> Result<(), String> {
        if p <= 1 {
            return Ok(());
        }
        let module = FUSED_XTWX_CACHE
            .get_or_compile(ctx, "fused_xtwx", FUSED_XTWX_PTX_SOURCE)
            .map_err(|e| format!("fused_xtwx module (sym): {e}"))?;
        let func = module
            .load_function("symmetrize_lower")
            .map_err(|e| format!("load symmetrize_lower: {e}"))?;
        let p_i = to_i32(p)?;
        let num_strict = p * (p - 1) / 2;
        let num_strict_u32 = u32::try_from(num_strict)
            .map_err(|_| format!("symmetrize_lower: num_strict {num_strict} > u32"))?;
        const BLOCK: u32 = 256;
        let grid = num_strict_u32.div_ceil(BLOCK).max(1);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder.arg(a_dev);
        builder.arg(&p_i);
        // SAFETY: a_dev is p*p col-major f64; each of the num_strict threads
        // writes one upper-triangle entry mirrored from the lower triangle.
        unsafe { builder.launch(cfg) }.map_err(|e| format!("symmetrize_lower launch: {e}"))?;
        Ok(())
    }

    fn to_i32(value: usize) -> Result<i32, String> {
        i32::try_from(value).map_err(|_| format!("CUDA dimension {value} exceeds i32"))
    }

    /// The loop's vector kernels: axpy, the reductions, the step selection and the penalty products.
    const PIRLS_LOOP_PTX_SOURCE: &str = r#"
// __device__ annotation required by newer NVRTC JIT semantics (see
// gpu_kernels/pirls_row.rs common_device_prolog — the #2313 hardware sweep).
extern "C" {
    __device__ double fabs(double);
}

extern "C" __global__ void axpy_n(
    double alpha,
    const double* __restrict__ x,
    double* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] += alpha * x[i];
}

// Correct the projected score in place:
//   rhs = Qs^T score - S beta.
// `penalty_step` stores S + lm*I for the factorization, so subtracting its
// product and adding lm*beta recovers the model penalty S exactly.
extern "C" __global__ void correct_newton_rhs(
    double* __restrict__ rhs,
    const double* __restrict__ penalty_step,
    const double* __restrict__ beta,
    double lm,
    int p,
    double* __restrict__ penalty_beta
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p) return;
    double s_beta = 0.0;
    for (int j = 0; j < p; ++j) {
        s_beta += penalty_step[i + j * p] * beta[j];
    }
    penalty_beta[i] = s_beta;
    rhs[i] += -s_beta + lm * beta[i];
}

extern "C" __global__ void apply_penalty(
    const double* __restrict__ penalty_step,
    const double* __restrict__ vector,
    int p,
    double* __restrict__ output
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p) return;
    double value = 0.0;
    for (int j = 0; j < p; ++j) {
        value += penalty_step[i + j * p] * vector[j];
    }
    output[i] = value;
}

// Select the first acceptable member of the seven-point line-search ladder
// without exporting beta, direction, objectives, or refusal summaries.
//
// output layout:
//   [0] alpha, [1] accepted data deviance, [2] accepted penalized objective,
//   [3] halving index, [4] ||direction||_inf,
//   [5] first refusal row, [6] first refusal code, [7] all-refused flag.
extern "C" __global__ void select_alpha(
    const double* __restrict__ data_deviance,
    const unsigned int* __restrict__ refusal_summary,
    const double* __restrict__ beta,
    const double* __restrict__ direction,
    const double* __restrict__ penalty_beta_step,
    const double* __restrict__ penalty_direction_step,
    const double* __restrict__ direction_linf,
    double previous_deviance,
    double previous_objective,
    double lm,
    int p,
    double* __restrict__ output
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const double alphas[7] = {
        1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625
    };

    double penalty_beta = 0.0;
    double linear_coeff_half = 0.0;
    double direction_penalty = 0.0;
    for (int i = 0; i < p; ++i) {
        double s_beta = penalty_beta_step[i] - lm * beta[i];
        double s_direction = penalty_direction_step[i] - lm * direction[i];
        penalty_beta += beta[i] * s_beta;
        linear_coeff_half += direction[i] * s_beta;
        direction_penalty += direction[i] * s_direction;
    }

    output[0] = 0.0;
    output[1] = previous_deviance;
    output[2] = previous_objective;
    output[3] = 0.0;
    output[4] = direction_linf[0];
    output[5] = 4294967295.0;
    output[6] = 0.0;
    output[7] = 1.0;

    for (int k = 0; k < 7; ++k) {
        unsigned int row = refusal_summary[k];
        unsigned int code = refusal_summary[7 + k];
        if (k == 0 && row != 0xffffffffu) {
            output[5] = (double)row;
            output[6] = (double)code;
        }
        if (row == 0xffffffffu) {
            output[7] = 0.0;
            double alpha = alphas[k];
            double objective = data_deviance[k]
                + penalty_beta
                + 2.0 * alpha * linear_coeff_half
                + alpha * alpha * direction_penalty;
            if (isfinite(objective) && objective <= previous_objective) {
                output[0] = alpha;
                output[1] = data_deviance[k];
                output[2] = objective;
                output[3] = (double)k;
                return;
            }
        }
    }
}

extern "C" __global__ void deviance_sum(
    const double* __restrict__ d,
    int n,
    double* __restrict__ out
) {
    __shared__ double sm[1024];
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    double acc = 0.0;
    for (int i = tid; i < n; i += bdim) {
        acc += d[i];
    }
    sm[tid] = acc;
    __syncthreads();
    for (int stride = bdim / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sm[tid] += sm[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[0] = sm[0];
}

extern "C" __global__ void linf_norm(
    const double* __restrict__ v,
    int p,
    double* __restrict__ out
) {
    __shared__ double sm[1024];
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    double acc = 0.0;
    for (int i = tid; i < p; i += bdim) {
        double a = fabs(v[i]);
        if (a > acc) acc = a;
    }
    sm[tid] = acc;
    __syncthreads();
    for (int stride = bdim / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double r = sm[tid + stride];
            if (r > sm[tid]) sm[tid] = r;
        }
        __syncthreads();
    }
    if (tid == 0) out[0] = sm[0];
}

extern "C" __global__ void negate_n(
    double* __restrict__ v,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    v[i] = -v[i];
}

// Deterministically select the smallest failing row. out[0] is UINT_MAX on
// success, otherwise the row index; out[1] carries that row's refusal code.
extern "C" __global__ void status_first(
    const unsigned int* __restrict__ status,
    int n,
    unsigned int* __restrict__ out
) {
    __shared__ unsigned int sm_row[1024];
    __shared__ unsigned int sm_code[1024];
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    unsigned int best_row = 0xffffffffu;
    unsigned int best_code = 0u;
    for (int i = tid; i < n; i += bdim) {
        unsigned int code = status[i];
        if (code != 0u && (unsigned int)i < best_row) {
            best_row = (unsigned int)i;
            best_code = code;
        }
    }
    sm_row[tid] = best_row;
    sm_code[tid] = best_code;
    __syncthreads();
    for (int stride = bdim / 2; stride > 0; stride >>= 1) {
        if (tid < stride && sm_row[tid + stride] < sm_row[tid]) {
            sm_row[tid] = sm_row[tid + stride];
            sm_code[tid] = sm_code[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = sm_row[0];
        out[1] = sm_code[0];
    }
}

// Same deterministic reduction for the alpha-major [7*n] ladder status
// matrix. One block handles each alpha; outputs are row[0..7), code[7..14).
extern "C" __global__ void status_first_ladder(
    const unsigned int* __restrict__ status,
    int n,
    unsigned int* __restrict__ out
) {
    __shared__ unsigned int sm_row[1024];
    __shared__ unsigned int sm_code[1024];
    int k = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    unsigned int best_row = 0xffffffffu;
    unsigned int best_code = 0u;
    const unsigned int* candidate = status + ((long long)k * n);
    for (int i = tid; i < n; i += bdim) {
        unsigned int code = candidate[i];
        if (code != 0u && (unsigned int)i < best_row) {
            best_row = (unsigned int)i;
            best_code = code;
        }
    }
    sm_row[tid] = best_row;
    sm_code[tid] = best_code;
    __syncthreads();
    for (int stride = bdim / 2; stride > 0; stride >>= 1) {
        if (tid < stride && sm_row[tid + stride] < sm_row[tid]) {
            sm_row[tid] = sm_row[tid + stride];
            sm_code[tid] = sm_code[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[k] = sm_row[0];
        out[7 + k] = sm_code[0];
    }
}
"#;

    static PIRLS_LOOP_CACHE: PtxModuleCache = PtxModuleCache::new();

    /// Per-fit device buffers of [`pirls_loop`].
    pub(crate) struct PirlsLoopWorkspace {
        pub beta_dev: CudaSlice<f64>,
        pub eta_dev: CudaSlice<f64>,
        /// Solve-row buffers: `grad_eta`, `w_solver`, `deviance`, `status`.
        pub row_solve: SolveRowBuffers,
        /// Alpha-ladder buffers: `objective[7]`, alpha-major `status[7*n]`.
        pub alpha_ladder: AlphaLadderDevBuffers,
        pub direction_dev: CudaSlice<f64>,
        /// `Sδ`, consumed by `select_alpha`.
        pub penalty_direction_dev: CudaSlice<f64>,
        pub xd_dev: CudaSlice<f64>,
        pub scalar_dev: CudaSlice<f64>,
        /// Compact alpha-selection record, written and selected entirely on
        /// device, then downloaded in one synchronization per Newton step.
        /// Layout is documented by `select_alpha`.
        pub alpha_selection_dev: CudaSlice<f64>,
        /// Fourteen u32 scratch slots: row/code pairs for one row surface or
        /// all seven alpha-ladder candidates.
        pub status_u32_dev: CudaSlice<u32>,
    }

    impl PirlsLoopWorkspace {
        pub fn allocate(
            shared: &PirlsGpuSharedData,
            stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        ) -> Result<Self, String> {
            let n = shared.n;
            let p = shared.p;
            let alloc_f64 = |label: &'static str, len: usize| {
                stream
                    .alloc_zeros::<f64>(len)
                    .map_err(|e| format!("pirls loop alloc {label}: {e}"))
            };
            Ok(Self {
                beta_dev: alloc_f64("beta", p)?,
                eta_dev: alloc_f64("eta", n)?,
                row_solve: SolveRowBuffers::allocate(stream, n)
                    .map_err(|e| format!("pirls loop alloc row_solve: {e}"))?,
                alpha_ladder: AlphaLadderDevBuffers::allocate(stream, n)
                    .map_err(|e| format!("pirls loop alloc alpha_ladder: {e}"))?,
                direction_dev: alloc_f64("direction", p)?,
                penalty_direction_dev: alloc_f64("penalty direction", p)?,
                xd_dev: alloc_f64("xd", n)?,
                scalar_dev: alloc_f64("scalar", 1)?,
                alpha_selection_dev: alloc_f64("alpha selection", 8)?,
                status_u32_dev: stream
                    .alloc_zeros::<u32>(14)
                    .map_err(|e| format!("pirls loop alloc status_u32: {e}"))?,
            })
        }
    }

    /// The point [`pirls_loop`] converged to, in the coordinates of `S_λ`.
    #[derive(Debug)]
    pub(crate) struct DeviceMode {
        pub beta: Array1<f64>,
        /// `Qsᵀ XᵀWX Qs + S_λ` with the row model's curvature weights at `beta`.
        pub penalized_hessian: Array2<f64>,
        pub iterations: usize,
        /// Decrease of `D + βᵀS_λβ` over the last step.
        pub last_objective_change: f64,
        pub last_step_size: f64,
        pub last_step_halving: usize,
    }

    /// The largest `D + βᵀS_λβ` a step from (`deviance`, `objective`) may reach and still count as no increase:
    /// the CPU loop's rounding band on its objective `½(D + βᵀS_λβ)`, doubled with the objective. Without the
    /// band a step at the mode is refused for a last-bit increase and the loop never converges.
    pub(super) fn acceptance_ceiling(n: usize, p: usize, deviance: f64, objective: f64) -> f64 {
        objective
            + crate::pirls::objective_rounding_band(
                n,
                p,
                deviance.abs() + (objective - deviance).abs(),
            )
    }

    /// Undamped Newton's method with a step ladder of seven halvings, from `start` to the minimum of
    /// `D(β) + βᵀS_λβ`. One compact record per iteration crosses to the host; `β` and the Hessian cross once.
    ///
    /// `None` when the iteration does not reach a mode: a refused row, an indefinite Hessian, a ladder without
    /// a non-increasing step, or `max_iterations`. Each of these needs the damping or the typed error of the
    /// CPU loop. An `Err` is a fault of the device.
    pub(super) fn pirls_loop(
        shared: &PirlsGpuSharedData,
        ws: &mut SigmaPirlsGpuWorkspace,
        loop_ws: &mut PirlsLoopWorkspace,
        rows: &PirlsRowModel,
        start: ArrayView1<'_, f64>,
        penalty: ArrayView2<'_, f64>,
        max_iterations: usize,
        tolerance: f64,
    ) -> Result<Option<DeviceMode>, String> {
        let n = shared.n;
        let p = shared.p;
        if start.len() != p || penalty.dim() != (p, p) {
            return Err(format!(
                "start of length {} and penalty of shape {:?} do not match p={p}",
                start.len(),
                penalty.dim()
            ));
        }
        ws.stream
            .memcpy_htod(
                start.as_slice().ok_or("start not contiguous")?,
                &mut loop_ws.beta_dev,
            )
            .map_err(|e| format!("upload start: {e}"))?;
        ws.stream
            .memcpy_htod(to_col_major(&penalty).as_ref(), &mut ws.penalty_dev)
            .map_err(|e| format!("upload penalty: {e}"))?;

        let backend = PirlsRowBackend::probe().map_err(|e| format!("pirls_row backend: {e}"))?;
        let loop_module = PIRLS_LOOP_CACHE
            .get_or_compile(&shared.ctx, "pirls_loop", PIRLS_LOOP_PTX_SOURCE)
            .map_err(|e| format!("pirls loop module: {e}"))?;
        let kernel = |name: &str| {
            loop_module
                .load_function(name)
                .map_err(|e| format!("load {name}: {e}"))
        };
        let axpy_n = kernel("axpy_n")?;
        let deviance_sum = kernel("deviance_sum")?;
        let linf_norm = kernel("linf_norm")?;
        let status_first = kernel("status_first")?;
        let status_first_ladder = kernel("status_first_ladder")?;
        let select_alpha = kernel("select_alpha")?;
        let apply_penalty = kernel("apply_penalty")?;
        let correct_newton_rhs = kernel("correct_newton_rhs")?;
        // The kernels take a Levenberg–Marquardt shift; this loop never damps.
        let no_damping = 0.0_f64;
        let p_i = to_i32(p)?;

        // η = X·(Qs·β) + offset.
        let plain = cublasOperation_t::CUBLAS_OP_N;
        gemv(
            &ws.blas,
            plain,
            p,
            p,
            &ws.qs_dev,
            &loop_ws.beta_dev,
            &mut ws.beta_orig_dev,
        )?;
        gemv(
            &ws.blas,
            plain,
            n,
            p,
            &shared.x_original_dev,
            &ws.beta_orig_dev,
            &mut loop_ws.eta_dev,
        )?;
        axpy(
            &ws.stream,
            &axpy_n,
            1.0,
            &shared.offset_dev,
            &mut loop_ws.eta_dev,
            n,
        )?;
        launch_solve_row_on_stream(
            backend,
            rows,
            &ws.stream,
            n,
            &loop_ws.eta_dev,
            &shared.y_dev,
            &shared.prior_w_dev,
            &mut loop_ws.row_solve,
        )
        .map_err(|e| format!("rows at the start: {e}"))?;
        if !rows_accepted(
            &ws.stream,
            &status_first,
            &loop_ws.row_solve.status,
            n,
            &mut loop_ws.status_u32_dev,
        )? {
            return Ok(None);
        }
        let mut deviance = reduce_scalar(
            &ws.stream,
            &deviance_sum,
            &loop_ws.row_solve.deviance,
            n,
            &mut loop_ws.scalar_dev,
            "deviance at the start",
        )?;
        let mut objective = deviance + start.dot(&penalty.dot(&start));

        for iteration in 1..=max_iterations {
            if !newton_direction(shared, ws, loop_ws, &correct_newton_rhs)? {
                return Ok(None);
            }
            launch_scalar_reduction(
                &ws.stream,
                &linf_norm,
                &loop_ws.direction_dev,
                p,
                &mut loop_ws.scalar_dev,
                "direction norm",
            )?;
            // xδ = X·(Qs·δ).
            gemv(
                &ws.blas,
                plain,
                p,
                p,
                &ws.qs_dev,
                &loop_ws.direction_dev,
                &mut ws.dir_orig_dev,
            )?;
            gemv(
                &ws.blas,
                plain,
                n,
                p,
                &shared.x_original_dev,
                &ws.dir_orig_dev,
                &mut loop_ws.xd_dev,
            )?;

            // One launch evaluates the deviance and the row refusals at every step of the ladder; the penalty
            // is an exact quadratic along δ, so the selection needs only coefficient-space vectors.
            loop_ws
                .alpha_ladder
                .zero(&ws.stream)
                .map_err(|e| format!("zero the step ladder: {e}"))?;
            launch_alpha_ladder_on_stream(
                backend,
                rows,
                &ws.stream,
                n,
                &loop_ws.eta_dev,
                &loop_ws.xd_dev,
                &shared.y_dev,
                &shared.prior_w_dev,
                &mut loop_ws.alpha_ladder,
            )
            .map_err(|e| format!("step ladder: {e}"))?;
            launch_ladder_status_first_reduction(
                &ws.stream,
                &status_first_ladder,
                &loop_ws.alpha_ladder.status_dev,
                n,
                &mut loop_ws.status_u32_dev,
            )?;
            let mut builder = ws.stream.launch_builder(&apply_penalty);
            builder.arg(&ws.penalty_dev);
            builder.arg(&loop_ws.direction_dev);
            builder.arg(&p_i);
            builder.arg(&mut loop_ws.penalty_direction_dev);
            // SAFETY: apply_penalty covers p output rows and reads a
            // column-major p×p matrix plus one p-vector.
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: ((p as u32).div_ceil(256).max(1), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| format!("apply penalty to direction: {e}"))?;
            let ceiling = acceptance_ceiling(n, p, deviance, objective);
            let mut builder = ws.stream.launch_builder(&select_alpha);
            builder.arg(&loop_ws.alpha_ladder.objective_dev);
            builder.arg(&loop_ws.status_u32_dev);
            builder.arg(&loop_ws.beta_dev);
            builder.arg(&loop_ws.direction_dev);
            builder.arg(&ws.beta_orig_dev);
            builder.arg(&loop_ws.penalty_direction_dev);
            builder.arg(&loop_ws.scalar_dev);
            builder.arg(&deviance);
            builder.arg(&ceiling);
            builder.arg(&no_damping);
            builder.arg(&p_i);
            builder.arg(&mut loop_ws.alpha_selection_dev);
            // SAFETY: select_alpha is a single-thread coefficient-space
            // reduction over p-sized vectors, with seven ladder objectives
            // and fourteen refusal-summary inputs.
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| format!("select the step: {e}"))?;
            let selection = ws
                .stream
                .clone_dtoh(&loop_ws.alpha_selection_dev)
                .map_err(|e| format!("download the step selection: {e}"))?;
            let alpha = selection[0];
            if alpha == 0.0 {
                return Ok(None);
            }
            axpy(
                &ws.stream,
                &axpy_n,
                alpha,
                &loop_ws.direction_dev,
                &mut loop_ws.beta_dev,
                p,
            )?;
            axpy(
                &ws.stream,
                &axpy_n,
                alpha,
                &loop_ws.xd_dev,
                &mut loop_ws.eta_dev,
                n,
            )?;
            launch_solve_row_on_stream(
                backend,
                rows,
                &ws.stream,
                n,
                &loop_ws.eta_dev,
                &shared.y_dev,
                &shared.prior_w_dev,
                &mut loop_ws.row_solve,
            )
            .map_err(|e| format!("rows at the accepted step: {e}"))?;
            if !rows_accepted(
                &ws.stream,
                &status_first,
                &loop_ws.row_solve.status,
                n,
                &mut loop_ws.status_u32_dev,
            )? {
                return Ok(None);
            }

            let last_objective_change = objective - selection[2];
            deviance = selection[1];
            objective = selection[2];
            let direction_norm = selection[4];
            if direction_norm <= tolerance
                && last_objective_change.abs() <= tolerance * (1.0 + objective.abs())
            {
                assemble_penalized_hessian(shared, ws, &loop_ws.row_solve.w_solver)?;
                let hessian = ws
                    .stream
                    .clone_dtoh(&ws.h_dev)
                    .map_err(|e| format!("download H: {e}"))?;
                return Ok(Some(DeviceMode {
                    beta: download_vec(&ws.stream, &loop_ws.beta_dev)?,
                    penalized_hessian: from_col_major(&hessian, p, p)
                        .ok_or("H layout conversion failed")?,
                    iterations: iteration,
                    last_objective_change,
                    last_step_size: alpha,
                    last_step_halving: selection[3] as usize,
                }));
            }
        }
        Ok(None)
    }

    /// `ws.h_dev = Qsᵀ·Xᵀdiag(w)X·Qs + S_λ`.
    fn assemble_penalized_hessian(
        shared: &PirlsGpuSharedData,
        ws: &mut SigmaPirlsGpuWorkspace,
        w: &CudaSlice<f64>,
    ) -> Result<(), String> {
        let n = shared.n;
        let p = shared.p;
        let x = &shared.x_original_dev;
        let (plain, transposed) = (
            cublasOperation_t::CUBLAS_OP_N,
            cublasOperation_t::CUBLAS_OP_T,
        );
        if let Some(ref mut wx) = ws.wx_dev {
            left_scale_rows(&ws.blas, &ws.stream, n, p, x, w, wx)?;
            gemm(&ws.blas, transposed, p, p, n, x, wx, &mut ws.xtwx_dev)?;
        } else {
            launch_xtwx_lower(&ws.stream, &shared.ctx, n, p, x, w, &mut ws.xtwx_dev)?;
            launch_symmetrize_lower(&ws.stream, &shared.ctx, p, &mut ws.xtwx_dev)?;
        }
        gemm(
            &ws.blas,
            plain,
            p,
            p,
            p,
            &ws.xtwx_dev,
            &ws.qs_dev,
            &mut ws.qs_tmp_dev,
        )?;
        gemm(
            &ws.blas,
            transposed,
            p,
            p,
            p,
            &ws.qs_dev,
            &ws.qs_tmp_dev,
            &mut ws.h_dev,
        )?;
        geam_add_inplace(&ws.blas, &ws.stream, p, &mut ws.h_dev, &ws.penalty_dev)
    }

    /// `loop_ws.direction_dev = H⁻¹(Qsᵀ·Xᵀscore − S_λβ)` from the rows at `β`, leaving `S_λβ` in
    /// `ws.beta_orig_dev` for the step selection. `false` when `H` is not positive definite.
    fn newton_direction(
        shared: &PirlsGpuSharedData,
        ws: &mut SigmaPirlsGpuWorkspace,
        loop_ws: &mut PirlsLoopWorkspace,
        correct_newton_rhs: &cudarc::driver::CudaFunction,
    ) -> Result<bool, String> {
        let n = shared.n;
        let p = shared.p;
        let p_i = to_i32(p)?;
        let no_damping = 0.0_f64;
        let x = &shared.x_original_dev;
        let score = &loop_ws.row_solve.grad_eta;
        let transposed = cublasOperation_t::CUBLAS_OP_T;
        assemble_penalized_hessian(shared, ws, &loop_ws.row_solve.w_solver)?;
        if ws.wx_dev.is_some() {
            gemv(&ws.blas, transposed, n, p, x, score, &mut ws.rhs_dev)?;
        } else {
            launch_xtscore(&ws.stream, &shared.ctx, n, p, x, score, &mut ws.rhs_dev)?;
        }
        gemv(
            &ws.blas,
            transposed,
            p,
            p,
            &ws.qs_dev,
            &ws.rhs_dev,
            &mut ws.beta_orig_dev,
        )?;
        ws.stream
            .memcpy_dtod(&ws.beta_orig_dev, &mut ws.rhs_dev)
            .map_err(|e| format!("copy the projected score: {e}"))?;
        // The correction stays on the device: a host round trip here drains the stream every iteration (#2430).
        let mut builder = ws.stream.launch_builder(correct_newton_rhs);
        builder.arg(&mut ws.rhs_dev);
        builder.arg(&ws.penalty_dev);
        builder.arg(&loop_ws.beta_dev);
        builder.arg(&no_damping);
        builder.arg(&p_i);
        builder.arg(&mut ws.beta_orig_dev);
        // SAFETY: correct_newton_rhs receives p-sized rhs/beta vectors and a
        // column-major p×p penalty matrix; the launch covers p threads.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: ((p as u32).div_ceil(256).max(1), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| format!("subtract the penalty gradient: {e}"))?;
        potrf_in_place_reuse(
            &ws.solver,
            &ws.stream,
            p,
            ws.potrf_lwork,
            &mut ws.h_dev,
            &mut ws.potrf_work_dev,
            &mut ws.potrf_info_dev,
        )?;
        potrs_in_place_reuse(
            &ws.solver,
            &ws.stream,
            p,
            1,
            &ws.h_dev,
            &mut ws.rhs_dev,
            &mut ws.potrs_info_dev,
        )?;
        // A positive `info` names the leading minor that is not positive definite; a negative one, a bad argument.
        let info = ws
            .stream
            .clone_dtoh(&ws.potrf_info_dev)
            .map_err(|e| format!("download potrf info: {e}"))?[0];
        if info > 0 {
            return Ok(false);
        }
        if info < 0 {
            return Err(format!("cusolverDnDpotrf refused argument {}", -info));
        }
        check_deferred_potrs_info(&ws.stream, &ws.potrs_info_dev)?;
        ws.stream
            .memcpy_dtod(&ws.rhs_dev, &mut loop_ws.direction_dev)
            .map_err(|e| format!("copy the direction: {e}"))?;
        Ok(true)
    }

    /// `y = op(A)·x` for a column-major `rows×cols` device matrix.
    fn gemv(
        blas: &CudaBlas,
        trans: cublasOperation_t,
        rows: usize,
        cols: usize,
        a: &CudaSlice<f64>,
        x: &CudaSlice<f64>,
        y: &mut CudaSlice<f64>,
    ) -> Result<(), String> {
        let (m, n) = (to_i32(rows)?, to_i32(cols)?);
        let cfg = GemvConfig::<f64> {
            trans,
            m,
            n,
            alpha: 1.0,
            lda: m,
            incx: 1,
            beta: 0.0,
            incy: 1,
        };
        // SAFETY: every caller passes a rows·cols matrix and vectors of the lengths `op(A)` implies.
        unsafe { blas.gemv(cfg, a, x, y) }.map_err(|e| format!("cublas dgemv: {e}"))
    }

    fn axpy(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        func: &cudarc::driver::CudaFunction,
        alpha: f64,
        x_dev: &CudaSlice<f64>,
        y_dev: &mut CudaSlice<f64>,
        n: usize,
    ) -> Result<(), String> {
        const THREADS: u32 = 256;
        let n_i = to_i32(n)?;
        let n_u = u32::try_from(n).map_err(|_| format!("axpy n={n} > u32"))?;
        let grid = n_u.div_ceil(THREADS).max(1);
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(func);
        builder.arg(&alpha);
        builder.arg(x_dev);
        builder.arg(y_dev);
        builder.arg(&n_i);
        // SAFETY: axpy_n signature is (double, const double*, double*, int);
        // both vectors length n.
        unsafe { builder.launch(cfg) }.map_err(|e| format!("axpy launch: {e}"))?;
        Ok(())
    }

    fn launch_scalar_reduction(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        func: &cudarc::driver::CudaFunction,
        src: &CudaSlice<f64>,
        len: usize,
        scalar_dev: &mut CudaSlice<f64>,
        label: &'static str,
    ) -> Result<(), String> {
        const THREADS: u32 = 1024;
        let len_i = to_i32(len)?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(func);
        builder.arg(src);
        builder.arg(&len_i);
        builder.arg(&mut *scalar_dev);
        // SAFETY: kernel signature (const double*, int, double*). The
        // `&mut *scalar_dev` reborrow keeps `scalar_dev` available for the
        // caller after the asynchronous launch.
        unsafe { builder.launch(cfg) }.map_err(|e| format!("{label} reduce launch: {e}"))?;
        Ok(())
    }

    fn reduce_scalar(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        func: &cudarc::driver::CudaFunction,
        src: &CudaSlice<f64>,
        len: usize,
        scalar_dev: &mut CudaSlice<f64>,
        label: &'static str,
    ) -> Result<f64, String> {
        launch_scalar_reduction(stream, func, src, len, scalar_dev, label)?;
        let host = stream
            .clone_dtoh(scalar_dev)
            .map_err(|e| format!("download {label}: {e}"))?;
        Ok(host[0])
    }

    /// Whether the row kernel evaluated every row, by one scalar-sized transfer.
    fn rows_accepted(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        status_first: &cudarc::driver::CudaFunction,
        status: &CudaSlice<u32>,
        n: usize,
        first: &mut CudaSlice<u32>,
    ) -> Result<bool, String> {
        let n_i = to_i32(n)?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(status_first);
        builder.arg(status);
        builder.arg(&n_i);
        builder.arg(&mut *first);
        // SAFETY: status_first kernel signature (const unsigned int*, int,
        // unsigned int*). The output has at least two u32 slots.
        unsafe { builder.launch(cfg) }.map_err(|e| format!("row status reduction: {e}"))?;
        let first = stream
            .clone_dtoh(first)
            .map_err(|e| format!("download row status: {e}"))?;
        Ok(first[0] == u32::MAX)
    }

    /// Reduce the alpha-major `[7*n]` status matrix in one seven-block launch,
    /// leaving all summaries device-resident for the alpha selector.
    fn launch_ladder_status_first_reduction(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        func: &cudarc::driver::CudaFunction,
        src: &CudaSlice<u32>,
        n: usize,
        status_dev: &mut CudaSlice<u32>,
    ) -> Result<(), String> {
        const THREADS: u32 = 1024;
        let n_i = to_i32(n)?;
        let cfg = LaunchConfig {
            grid_dim: (ALPHA_LADDER_LEN as u32, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(func);
        builder.arg(src);
        builder.arg(&n_i);
        builder.arg(&mut *status_dev);
        // SAFETY: status_first_ladder signature is (const u32*, int, u32*);
        // status_dev owns 14 slots (seven rows followed by seven codes).
        unsafe { builder.launch(cfg) }
            .map_err(|e| format!("alpha-ladder status reduction launch: {e}"))?;
        Ok(())
    }

    fn download_vec(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        dev: &CudaSlice<f64>,
    ) -> Result<Array1<f64>, String> {
        let host = stream
            .clone_dtoh(dev)
            .map_err(|e| format!("download vec: {e}"))?;
        Ok(Array1::from_vec(host))
    }
}

/// `Xᵀ·diag(w)·X`, on the device when the policy resolves one and on the CPU otherwise.
pub fn weighted_crossprod_gpu(
    x: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, String> {
    #[cfg(not(target_os = "linux"))]
    {
        return weighted_crossprod_cpu(x, weights);
    }

    #[cfg(target_os = "linux")]
    {
        if gam_gpu::device_runtime::GpuRuntime::resolve(gam_gpu::global_policy())
            .map_err(|error| error.to_string())?
            .is_none()
        {
            return weighted_crossprod_cpu(x, weights);
        }
        cuda::weighted_crossprod(x, weights)
    }
}

fn weighted_crossprod_cpu(
    x: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, String> {
    let (n, p) = x.dim();
    if weights.len() != n {
        return Err(format!(
            "weights length {} does not match rows {n}",
            weights.len()
        ));
    }
    if n == 0 || p == 0 {
        return Err("the cross-product of an empty design is not defined".to_string());
    }
    Ok(crate::estimate::reml::assembly::xt_diag_x_dense(
        &x.to_owned(),
        &weights.to_owned(),
    ))
}

/// Upload one fit and run [`cuda::pirls_loop`] on it from `start`. `x` is the design before the
/// reparameterisation `qs`; `start` and `penalty` are in the coordinates after it.
#[cfg(target_os = "linux")]
pub(crate) fn solve_pirls_on_device(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    prior_w: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    qs: Option<ArrayView2<'_, f64>>,
    rows: &PirlsRowModel,
    start: ArrayView1<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    max_iterations: usize,
    tolerance: f64,
) -> Result<Option<cuda::DeviceMode>, String> {
    gam_gpu::device_runtime::GpuRuntime::require()
        .map_err(|error| format!("cannot run P-IRLS on a device: {error}"))?;
    let shared = PirlsGpuSharedData::upload_impl(x, y, prior_w, offset)?;
    let mut ws = SigmaPirlsGpuWorkspace::allocate_impl(&shared)?;
    if let Some(qs) = qs {
        cuda::upload_qs(&mut ws, qs)?;
    }
    let mut loop_ws = cuda::PirlsLoopWorkspace::allocate(&shared, &ws.stream)?;
    cuda::pirls_loop(
        &shared,
        &mut ws,
        &mut loop_ws,
        rows,
        start,
        penalty,
        max_iterations,
        tolerance,
    )
}

#[cfg(all(test, target_os = "linux"))]
mod device_loop_tests {
    use super::*;
    use crate::gpu_kernels::pirls_row::PirlsRowFamily;
    use crate::pirls::HessianCurvatureKind;
    use gam_linalg::faer_ndarray::FaerCholesky;
    use ndarray::{Array1, arr2};
    use std::time::Instant;

    const LOGIT: PirlsRowModel = PirlsRowModel {
        family: PirlsRowFamily::BernoulliLogit,
        curvature: HessianCurvatureKind::Fisher,
        gamma_shape: None,
    };

    /// A step whose objective rises by no more than the arithmetic is accepted, a resolvable rise is not, and a
    /// penalty that cancels against the deviance does not narrow the band.
    #[test]
    fn the_step_ladder_accepts_a_plateau_and_refuses_an_increase() {
        let (n, p) = (1_000, 20);
        for (deviance, penalty) in [(1_234.5_f64, 6.5_f64), (0.0, 3.0), (80.0, 0.0)] {
            let objective = deviance + penalty;
            let ceiling = cuda::acceptance_ceiling(n, p, deviance, objective);
            assert!(objective.next_up() <= ceiling);
            assert!(objective * (1.0 + 1e-9) > ceiling);
            // The CPU loop's band is on half this objective.
            let cpu = crate::pirls::objective_rounding_band(n, p, 0.5 * deviance + 0.5 * penalty);
            assert!((ceiling - objective - 2.0 * cpu).abs() <= 2.0 * f64::EPSILON * objective);
        }
    }

    /// `X` from a fixed sine pattern, `y` a deterministic Bernoulli draw from a small `β`, and a `1e-3` ridge.
    fn logit_fixture(n: usize, p: usize) -> (Array2<f64>, Array1<f64>, Array2<f64>) {
        let beta = Array1::from_shape_fn(p, |j| 0.05 * (j as f64 - 0.5 * p as f64) / p as f64);
        let x = Array2::from_shape_fn((n, p), |(i, j)| {
            ((i as f64 + j as f64 * 17.0) * 0.001).sin()
        });
        let y = x
            .dot(&beta)
            .iter()
            .enumerate()
            .map(|(i, &eta)| f64::from((i as f64 * 1.31).fract() < 1.0 / (1.0 + (-eta).exp())))
            .collect();
        (x, y, Array2::eye(p) * 1e-3)
    }

    /// `Xᵀ(y − μ) − Sβ` and the logistic weights at `β`.
    fn logit_score(
        x: &Array2<f64>,
        y: &Array1<f64>,
        penalty: &Array2<f64>,
        beta: &Array1<f64>,
    ) -> (Array1<f64>, Array1<f64>) {
        let mu = x.dot(beta).mapv(|eta| 1.0 / (1.0 + (-eta).exp()));
        let score = x.t().dot(&(y - &mu)) - penalty.dot(beta);
        (score, mu.mapv(|m| m * (1.0 - m)))
    }

    /// `iterations` Newton steps for the same problem on the host.
    fn logit_newton(
        x: &Array2<f64>,
        y: &Array1<f64>,
        penalty: &Array2<f64>,
        iterations: usize,
    ) -> Array1<f64> {
        let mut beta = Array1::zeros(x.ncols());
        for _ in 0..iterations {
            let (score, w) = logit_score(x, y, penalty, &beta);
            let wx = x * &w.insert_axis(ndarray::Axis(1));
            let factor = (x.t().dot(&wx) + penalty)
                .cholesky(faer::Side::Lower)
                .expect("the ridge makes the Hessian positive definite");
            beta += &factor.solvevec(&score);
        }
        beta
    }

    /// Without a device the loop must refuse rather than invent a result (#1551). With one it must reach the
    /// penalized mode, match the host iterate for iterate, and beat the host's time over the same iterations.
    #[test]
    fn hill_climb_loop_declines_without_device_else_beats_cpu_on_large_scale_logit() {
        let p = 44;
        let (x, y, penalty) = logit_fixture(4_000, p);
        let (score, _) = logit_score(&x, &y, &penalty, &logit_newton(&x, &y, &penalty, 30));
        assert!(
            score.iter().all(|s| s.abs() <= 1e-6),
            "the host reference did not converge"
        );

        let start = Array1::<f64>::zeros(p);
        let device = gam_gpu::device_runtime::GpuRuntime::resolve(gam_gpu::GpuPolicy::Auto)
            .unwrap_or_else(|error| panic!("GPU probe fault: {error}"));
        if device.is_none() {
            let ones = Array1::<f64>::ones(4_000);
            let refusal = solve_pirls_on_device(
                x.view(),
                y.view(),
                ones.view(),
                Array1::zeros(4_000).view(),
                None,
                &LOGIT,
                start.view(),
                penalty.view(),
                30,
                1e-6,
            )
            .expect_err("no device on this host, yet the device loop returned a result");
            assert!(
                refusal.contains("cannot run P-IRLS on a device"),
                "{refusal}"
            );
            return;
        }

        let n = 80_000;
        let (x, y, penalty) = logit_fixture(n, p);
        let shared = PirlsGpuSharedData::upload_impl(
            x.view(),
            y.view(),
            Array1::ones(n).view(),
            Array1::zeros(n).view(),
        )
        .expect("upload");
        let mut ws = SigmaPirlsGpuWorkspace::allocate_impl(&shared).expect("workspace");
        let mut loop_ws =
            cuda::PirlsLoopWorkspace::allocate(&shared, &ws.stream).expect("loop workspace");
        let mut solve = || {
            cuda::pirls_loop(
                &shared,
                &mut ws,
                &mut loop_ws,
                &LOGIT,
                start.view(),
                penalty.view(),
                30,
                1e-6,
            )
            .expect("device loop")
            .expect("the device loop must converge on a ridged logit fit")
        };
        // The first call in a process compiles the kernels (#2430); the second is the steady state.
        let warm = solve();
        let clock = Instant::now();
        let mode = solve();
        let device_seconds = clock.elapsed().as_secs_f64();
        assert_eq!(warm.beta, mode.beta);

        let clock = Instant::now();
        let host = logit_newton(&x, &y, &penalty, mode.iterations);
        let host_seconds = clock.elapsed().as_secs_f64();
        assert!((&mode.beta - &host).iter().all(|d| d.abs() <= 1e-8));
        let (score, w) = logit_score(&x, &y, &penalty, &mode.beta);
        assert!(score.iter().all(|s| s.abs() <= 1e-6));
        let hessian = x.t().dot(&(&x * &w.insert_axis(ndarray::Axis(1)))) + &penalty;
        assert!(
            (&mode.penalized_hessian - &hessian)
                .iter()
                .all(|d| d.abs() <= 1e-10 * n as f64)
        );
        eprintln!(
            "[hill_climb] n={n} p={p}: device {device_seconds:.3}s, host {host_seconds:.3}s over {} iterations",
            mode.iterations
        );
        assert!(
            host_seconds >= 2.0 * device_seconds,
            "the device loop must clearly beat the same host: {device_seconds:.3}s against {host_seconds:.3}s"
        );
    }

    /// An indefinite Hessian and a refused row are not device faults: the CPU loop has to answer them.
    #[test]
    fn a_solve_the_device_cannot_finish_is_declined_not_failed() {
        let device = gam_gpu::device_runtime::GpuRuntime::resolve(gam_gpu::GpuPolicy::Auto)
            .unwrap_or_else(|error| panic!("GPU probe fault: {error}"));
        let x = arr2(&[[1.0, 1.0], [0.5, 0.5], [-1.0, -1.0], [2.0, 2.0]]);
        let one = Array1::<f64>::ones(4);
        let offset = Array1::<f64>::zeros(4);
        let start = Array1::<f64>::zeros(2);
        for (y, penalty) in [
            // Collinear columns without a penalty: H is singular, and −S is indefinite.
            (
                Array1::from(vec![1.0, 0.0, 0.0, 1.0]),
                Array2::eye(2) * -1.0,
            ),
            // A response outside [0, 1] is refused by the row kernel.
            (Array1::from(vec![1.0, 0.0, 2.0, 1.0]), Array2::eye(2)),
        ] {
            let solved = solve_pirls_on_device(
                x.view(),
                y.view(),
                one.view(),
                offset.view(),
                None,
                &LOGIT,
                start.view(),
                penalty.view(),
                30,
                1e-6,
            );
            if device.is_some() {
                assert!(solved.expect("not a device fault").is_none());
            } else {
                assert!(solved.is_err());
            }
        }
    }
}

/// CPU-fallback contract for the weighted-crossprod GPU dispatcher.
///
/// On a host with no usable CUDA runtime `weighted_crossprod_gpu` must fall back
/// to the dense CPU path, return `Ok`, and produce the exact XᵀWX.
#[cfg(test)]
mod weighted_crossprod_cpu_fallback_tests {
    use super::weighted_crossprod_gpu;
    use ndarray::{Array1, Array2};

    #[test]
    fn weighted_crossprod_gpu_cpu_fallback_matches_dense_xtwx() {
        // Small, below any GPU dispatch threshold → exercises the CPU fallback
        // on a CPU-only host (and stays Ok on a GPU host via the same contract).
        let x = Array2::<f64>::from_shape_fn((4, 3), |(i, j)| (i + j) as f64 + 1.0);
        let w = Array1::<f64>::from_vec(vec![0.5, 1.0, 1.5, 2.0]);

        let got = weighted_crossprod_gpu(x.view(), w.view())
            .expect("weighted_crossprod_gpu must return Ok via CPU fallback on a CPU-only host");

        // Reference XᵀWX = Σ_k w_k x_k x_kᵀ, formed directly.
        let (n, p) = x.dim();
        let mut expected = Array2::<f64>::zeros((p, p));
        for k in 0..n {
            for i in 0..p {
                for j in 0..p {
                    expected[[i, j]] += w[k] * x[[k, i]] * x[[k, j]];
                }
            }
        }

        assert_eq!(got.dim(), (p, p));
        for i in 0..p {
            for j in 0..p {
                let diff = (got[[i, j]] - expected[[i, j]]).abs();
                assert!(
                    diff <= 1e-10,
                    "XtWX[{i},{j}] mismatch: got vs expected diff={diff}"
                );
            }
        }
    }
}
