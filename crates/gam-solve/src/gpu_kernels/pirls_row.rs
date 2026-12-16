//! The CUDA row kernels of the device P-IRLS loop.
//!
//! For one `(response, link, curvature)` a kernel evaluates, at each row's `η`, the score `∂ℓ/∂η`, the curvature
//! weight `w` of the Newton Hessian `XᵀWX`, and the deviance contribution, or a refusal code when any of them is
//! not representable. Weights are never floored and `η` is never clamped: a refused row stops the device loop,
//! and the CPU loop answers it. The score is emitted directly, not through a working response, whose product
//! with a weight is unstable in the tails.
//!
//! Every triple compiles to its own module, cached for the process, so no kernel branches on a family.

#[cfg(target_os = "linux")]
use crate::pirls::HessianCurvatureKind;
#[cfg(target_os = "linux")]
use gam_gpu::gpu_error::{GpuError, GpuResultExt};

#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use cudarc::driver::{CudaContext, CudaModule};

// ────────────────────────────────────────────────────────────────────────
// Public selectors
// ────────────────────────────────────────────────────────────────────────

/// The `(response, link)` pairs with a device row kernel.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PirlsRowFamily {
    BernoulliLogit,
    BernoulliProbit,
    BernoulliCLogLog,
    PoissonLog,
    GammaLog,
}

impl PirlsRowFamily {
    pub const ALL: [Self; 5] = [
        Self::BernoulliLogit,
        Self::BernoulliProbit,
        Self::BernoulliCLogLog,
        Self::PoissonLog,
        Self::GammaLog,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BernoulliLogit => "bernoulli-logit",
            Self::BernoulliProbit => "bernoulli-probit",
            Self::BernoulliCLogLog => "bernoulli-cloglog",
            Self::PoissonLog => "poisson-log",
            Self::GammaLog => "gamma-log",
        }
    }

    /// CUDA `extern "C"` entry symbol for this family's solve-row kernel
    /// (writes only `grad_eta`, `w_solver`, `deviance`, `status`).
    pub const fn solve_kernel_name(self) -> &'static str {
        match self {
            Self::BernoulliLogit => "pirls_solve_bernoulli_logit",
            Self::BernoulliProbit => "pirls_solve_bernoulli_probit",
            Self::BernoulliCLogLog => "pirls_solve_bernoulli_cloglog",
            Self::PoissonLog => "pirls_solve_poisson_log",
            Self::GammaLog => "pirls_solve_gamma_log",
        }
    }

    /// CUDA `extern "C"` entry symbol for this family's alpha-ladder kernel
    /// (evaluates all step sizes in a single launch, outputs `objective[]` and
    /// `status[]` per alpha slot).
    pub const fn ladder_kernel_name(self) -> &'static str {
        match self {
            Self::BernoulliLogit => "pirls_ladder_bernoulli_logit",
            Self::BernoulliProbit => "pirls_ladder_bernoulli_probit",
            Self::BernoulliCLogLog => "pirls_ladder_bernoulli_cloglog",
            Self::PoissonLog => "pirls_ladder_poisson_log",
            Self::GammaLog => "pirls_ladder_gamma_log",
        }
    }
}

/// The row model of one device solve.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PirlsRowModel {
    pub family: PirlsRowFamily,
    pub curvature: HessianCurvatureKind,
    /// The Gamma kernel's extra argument, `None` for every other family.
    pub gamma_shape: Option<f64>,
}

#[cfg(target_os = "linux")]
impl PirlsRowModel {
    /// The kernel that evaluates `likelihood`'s rows as the CPU loop does, or `None` when there is none.
    ///
    /// Gaussian identity needs no loop. A Gamma shape the fit estimates is seeded from the start and refreshed at
    /// the converged predictor by the CPU loop, so only a shape the caller fixed can run here.
    pub(crate) fn for_likelihood(
        likelihood: &gam_problem::GlmLikelihoodSpec,
        link: &gam_problem::InverseLink,
    ) -> Result<Option<Self>, gam_problem::EstimationError> {
        use gam_problem::{InverseLink, ResolvedLikelihoodScale, ResponseFamily, StandardLink};
        let InverseLink::Standard(standard) = link else {
            return Ok(None);
        };
        let family = match (&likelihood.spec.response, standard) {
            (ResponseFamily::Binomial, StandardLink::Logit) => PirlsRowFamily::BernoulliLogit,
            (ResponseFamily::Binomial, StandardLink::Probit) => PirlsRowFamily::BernoulliProbit,
            (ResponseFamily::Binomial, StandardLink::CLogLog) => PirlsRowFamily::BernoulliCLogLog,
            (ResponseFamily::Poisson, StandardLink::Log) => PirlsRowFamily::PoissonLog,
            (ResponseFamily::Gamma, StandardLink::Log) => PirlsRowFamily::GammaLog,
            _ => return Ok(None),
        };
        let scale = likelihood
            .resolved_scale()
            .map_err(|error| gam_problem::EstimationError::InvalidInput(error.to_string()))?;
        let gamma_shape = match scale {
            ResolvedLikelihoodScale::Gamma {
                estimated: true, ..
            } => return Ok(None),
            ResolvedLikelihoodScale::Gamma { .. } => {
                Some(likelihood.resolved_gamma_shape().map_err(|error| {
                    gam_problem::EstimationError::InvalidInput(error.to_string())
                })?)
            }
            _ => None,
        };
        let curvature =
            if crate::pirls::supports_observed_hessian_curvature_for_likelihood(likelihood, link) {
                HessianCurvatureKind::Observed
            } else {
                HessianCurvatureKind::Fisher
            };
        Ok(Some(Self {
            family,
            curvature,
            gamma_shape,
        }))
    }
}

// ────────────────────────────────────────────────────────────────────────
// CUDA host harness
// ────────────────────────────────────────────────────────────────────────

/// Process-wide cache of compiled row modules.
#[cfg(target_os = "linux")]
pub(crate) struct PirlsRowBackend {
    ctx: Arc<CudaContext>,
    modules: gam_gpu::device_cache::KeyedPtxModuleCache<ModuleKey>,
}

/// The two kernels of a row model.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum KernelMode {
    /// Score, weight, deviance and status per row.
    SolveRow,
    /// Summed deviance per step of the ladder, and a status per row and step.
    AlphaLadder,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ModuleKey {
    family: PirlsRowFamily,
    curvature: HessianCurvatureKind,
    mode: KernelMode,
}

#[cfg(target_os = "linux")]
impl std::fmt::Display for ModuleKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} {}/{:?}",
            self.mode,
            self.family.as_str(),
            self.curvature
        )
    }
}

#[cfg(target_os = "linux")]
impl PirlsRowBackend {
    pub(crate) fn probe() -> Result<&'static Self, GpuError> {
        static BACKEND: gam_gpu::backend_probe::CachedBackend<PirlsRowBackend> =
            gam_gpu::backend_probe::CachedBackend::new();
        BACKEND.get_or_probe("pirls_row", |parts| {
            Ok(Self {
                ctx: parts.ctx,
                modules: gam_gpu::device_cache::KeyedPtxModuleCache::new(),
            })
        })
    }

    fn module_for(
        &self,
        rows: &PirlsRowModel,
        mode: KernelMode,
    ) -> Result<Arc<CudaModule>, GpuError> {
        let key = ModuleKey {
            family: rows.family,
            curvature: rows.curvature,
            mode,
        };
        // #1551: the keyed cache compiles through the device-arch-pinned
        // options — the ladder uses `atomicAdd(double*, double)`, which NVRTC
        // rejects under its default sub-sm_60 arch.
        self.modules
            .get_or_compile(&self.ctx, key, "pirls_row", |key| match key.mode {
                KernelMode::SolveRow => solve_row_source_for(key.family, key.curvature),
                KernelMode::AlphaLadder => ladder_source_for(key.family, key.curvature),
            })
    }
}

/// What the solve-row kernel writes: one entry per row in each buffer.
#[cfg(target_os = "linux")]
pub struct SolveRowBuffers {
    /// ∂ℓ/∂η_i — score for Xᵀg RHS formation.
    pub grad_eta: cudarc::driver::CudaSlice<f64>,
    /// Curvature weight of the row in XᵀWX.
    pub w_solver: cudarc::driver::CudaSlice<f64>,
    /// Per-row deviance contribution — summed for convergence check.
    pub deviance: cudarc::driver::CudaSlice<f64>,
    /// Zero on success, otherwise the row's deterministic refusal code.
    pub status: cudarc::driver::CudaSlice<u32>,
    pub n: usize,
}

#[cfg(target_os = "linux")]
impl SolveRowBuffers {
    /// Allocate the four solve-row output buffers (length `n`) on `stream`.
    pub fn allocate(stream: &Arc<cudarc::driver::CudaStream>, n: usize) -> Result<Self, GpuError> {
        let alloc_f64 = |label: &'static str| {
            stream
                .alloc_zeros::<f64>(n)
                .gpu_ctx_with(|err| format!("pirls_row solve alloc {label}: {err}"))
        };
        let alloc_u32 = |label: &'static str| {
            stream
                .alloc_zeros::<u32>(n)
                .gpu_ctx_with(|err| format!("pirls_row solve alloc {label}: {err}"))
        };
        Ok(Self {
            grad_eta: alloc_f64("grad_eta")?,
            w_solver: alloc_f64("w_solver")?,
            deviance: alloc_f64("deviance")?,
            status: alloc_u32("status")?,
            n,
        })
    }
}

/// Number of alpha step sizes in the fused alpha ladder.
#[cfg(target_os = "linux")]
pub(crate) const ALPHA_LADDER_LEN: usize = 7;

/// Device buffers for the fused alpha-ladder candidate-objective kernel.
///
/// **candidate-objective mode**: for each of the `ALPHA_LADDER_LEN` step
/// sizes α_k the kernel evaluates `η_trial_i = η_i + α_k · xδ_i`, computes
/// the per-row deviance, and atomically accumulates the sum into
/// `objective_dev[k]`. Each row writes its refusal code to
/// `status_dev[k * n + i]`.
#[cfg(target_os = "linux")]
pub struct AlphaLadderDevBuffers {
    /// Device: summed deviance for each alpha step, length `ALPHA_LADDER_LEN`.
    pub objective_dev: cudarc::driver::CudaSlice<f64>,
    /// Device: row refusal codes in alpha-major order, length
    /// `ALPHA_LADDER_LEN * n`.
    pub status_dev: cudarc::driver::CudaSlice<u32>,
    pub n: usize,
}

#[cfg(target_os = "linux")]
impl AlphaLadderDevBuffers {
    /// Allocate the ladder device buffers on `stream`.
    pub fn allocate(stream: &Arc<cudarc::driver::CudaStream>, n: usize) -> Result<Self, GpuError> {
        let status_len = ALPHA_LADDER_LEN.checked_mul(n).ok_or_else(|| {
            gam_gpu::gpu_err!("pirls_row ladder status length overflows: {ALPHA_LADDER_LEN} * {n}")
        })?;
        Ok(Self {
            objective_dev: stream
                .alloc_zeros::<f64>(ALPHA_LADDER_LEN)
                .gpu_ctx_with(|err| format!("pirls_row ladder alloc objective: {err}"))?,
            status_dev: stream
                .alloc_zeros::<u32>(status_len)
                .gpu_ctx_with(|err| format!("pirls_row ladder alloc status: {err}"))?,
            n,
        })
    }

    /// Zero all per-alpha accumulators in-place (call before each ladder launch).
    pub fn zero(&mut self, stream: &Arc<cudarc::driver::CudaStream>) -> Result<(), GpuError> {
        stream
            .memset_zeros(&mut self.objective_dev)
            .gpu_ctx_with(|err| format!("pirls_row ladder zero objective: {err}"))?;
        stream
            .memset_zeros(&mut self.status_dev)
            .gpu_ctx_with(|err| format!("pirls_row ladder zero status: {err}"))
    }
}

/// Evaluate the rows at `eta_dev` into `out`.
#[cfg(target_os = "linux")]
pub(crate) fn launch_solve_row_on_stream(
    backend: &PirlsRowBackend,
    rows: &PirlsRowModel,
    stream: &Arc<cudarc::driver::CudaStream>,
    n: usize,
    eta_dev: &cudarc::driver::CudaSlice<f64>,
    y_dev: &cudarc::driver::CudaSlice<f64>,
    prior_w_dev: &cudarc::driver::CudaSlice<f64>,
    out: &mut SolveRowBuffers,
) -> Result<(), GpuError> {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    if out.n != n {
        gam_gpu::gpu_bail!("solve-row buffers shape {} mismatches n={n}", out.n);
    }
    let module = backend.module_for(rows, KernelMode::SolveRow)?;
    let kernel_name = rows.family.solve_kernel_name();
    let func = module
        .load_function(kernel_name)
        .gpu_ctx_with(|err| format!("solve-row load_function({kernel_name}): {err}"))?;
    const THREADS_PER_BLOCK: u32 = 256;
    let n_u32 = u32::try_from(n)
        .map_err(|_| gam_gpu::gpu_err!("n={n} exceeds u32 for solve-row grid sizing"))?;
    let grid_x = n_u32.div_ceil(THREADS_PER_BLOCK).max(1);
    let n_i32 = i32::try_from(n)
        .map_err(|_| gam_gpu::gpu_err!("n={n} exceeds i32 for solve-row kernel argument"))?;
    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = stream.launch_builder(&func);
    builder.arg(&n_i32);
    builder.arg(eta_dev);
    builder.arg(y_dev);
    builder.arg(prior_w_dev);
    // GammaLog solve kernel has `double shape` before the output buffers.
    if let Some(shape) = rows.gamma_shape.as_ref() {
        builder.arg(shape);
    }
    builder.arg(&mut out.grad_eta);
    builder.arg(&mut out.w_solver);
    builder.arg(&mut out.deviance);
    builder.arg(&mut out.status);
    // SAFETY: solve_row_source_for emits for non-GammaLog:
    //   (int n, const f64* eta, const f64* y, const f64* prior_w,
    //    f64* grad_eta_out, f64* w_solver_out, f64* deviance_out, u32* status_out)
    // For GammaLog the signature inserts `double shape` after `prior_w`.
    // 4 outputs match the 4 SolveRowBuffers fields; grid covers all n rows with
    // per-thread guard `if (i >= n) return`.
    unsafe { builder.launch(cfg) }
        .gpu_ctx_with(|err| format!("solve-row launch({kernel_name}): {err}"))?;
    Ok(())
}

/// **candidate-objective / fused alpha-ladder** launcher.
///
/// Evaluates `η_trial_i = η_i + α_k · xδ_i` for all `i ∈ [0,n)` and all
/// `k ∈ [0, ALPHA_LADDER_LEN)` simultaneously.  Each thread atomically
/// accumulates the per-row deviance into `out.objective_dev[k]` and
/// writes each refusal code to `out.status_dev[k * n + i]`.
///
/// The grid is `(row_blocks × ALPHA_LADDER_LEN)`: block index `bx / n_blocks`
/// selects the alpha slot, `bx % n_blocks` selects the row tile.
///
/// Caller must call [`AlphaLadderDevBuffers::zero`] before each launch, then
/// reduce the alpha-major status matrix with the deterministic smallest-row
/// reducer, then read the seven objectives plus seven row/code summaries.
#[cfg(target_os = "linux")]
pub(crate) fn launch_alpha_ladder_on_stream(
    backend: &PirlsRowBackend,
    rows: &PirlsRowModel,
    stream: &Arc<cudarc::driver::CudaStream>,
    n: usize,
    eta_dev: &cudarc::driver::CudaSlice<f64>,
    xd_dev: &cudarc::driver::CudaSlice<f64>,
    y_dev: &cudarc::driver::CudaSlice<f64>,
    prior_w_dev: &cudarc::driver::CudaSlice<f64>,
    out: &mut AlphaLadderDevBuffers,
) -> Result<(), GpuError> {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    if out.n != n {
        gam_gpu::gpu_bail!("alpha-ladder buffers shape {} mismatches n={n}", out.n);
    }
    let module = backend.module_for(rows, KernelMode::AlphaLadder)?;
    let kernel_name = rows.family.ladder_kernel_name();
    let func = module
        .load_function(kernel_name)
        .gpu_ctx_with(|err| format!("alpha-ladder load_function({kernel_name}): {err}"))?;
    const THREADS_PER_BLOCK: u32 = 256;
    let n_u32 = u32::try_from(n)
        .map_err(|_| gam_gpu::gpu_err!("n={n} exceeds u32 for alpha-ladder grid sizing"))?;
    let row_blocks = n_u32.div_ceil(THREADS_PER_BLOCK).max(1);
    let n_i32 = i32::try_from(n)
        .map_err(|_| gam_gpu::gpu_err!("n={n} exceeds i32 for alpha-ladder kernel argument"))?;
    // Grid: x = row tile index (0..row_blocks), y = alpha index (0..ALPHA_LADDER_LEN).
    let cfg = LaunchConfig {
        grid_dim: (row_blocks, ALPHA_LADDER_LEN as u32, 1),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = stream.launch_builder(&func);
    builder.arg(&n_i32);
    builder.arg(eta_dev);
    builder.arg(xd_dev);
    builder.arg(y_dev);
    builder.arg(prior_w_dev);
    // GammaLog ladder kernel has `double shape` before the output buffers.
    if let Some(shape) = rows.gamma_shape.as_ref() {
        builder.arg(shape);
    }
    builder.arg(&mut out.objective_dev);
    builder.arg(&mut out.status_dev);
    // SAFETY: for non-GammaLog, ladder_source_for emits:
    //   (int n, const f64* eta, const f64* xd, const f64* y, const f64* prior_w,
    //    f64* objective_out, u32* status_out)
    // For GammaLog `double shape` is inserted after `prior_w`.
    // Grid is (row_blocks × ALPHA_LADDER_LEN); each thread reads alphas[] via
    // blockIdx.y, rows via blockIdx.x * blockDim.x + threadIdx.x (guarded by n).
    // Atomic double-precision add to objective_out[blockIdx.y]; each thread
    // owns status_out[blockIdx.y * n + i].
    unsafe { builder.launch(cfg) }
        .gpu_ctx_with(|err| format!("alpha-ladder launch({kernel_name}): {err}"))?;
    Ok(())
}

// ────────────────────────────────────────────────────────────────────────
// CUDA sources (one per family / curvature pair)
// ────────────────────────────────────────────────────────────────────────

/// Common device-side helpers shared across every family kernel.  The log-link
/// interval is injected from the same Rust constants used by the CPU oracle,
/// so the generated CUDA source cannot drift to a second domain policy.
#[cfg(target_os = "linux")]
fn common_device_prolog() -> String {
    // Brace-heavy CUDA source: keep it a plain raw string literal so every C
    // brace stays literal (no `format!` grammar to escape), and substitute the
    // two host solver bounds by unique sentinel token.
    r#"
// NVRTC math builtins: prototypes must carry an execution space. Newer
// NVRTC (CUDA 12.x JIT semantics) rejects unannotated declarations outright
// ("host functions are not allowed in JIT mode"), which failed every
// pirls_row kernel compile on real hardware while CPU-only CI stayed green
// (#2313 hardware sweep). `__device__` matches how the CUDA math library
// declares them; the definitions come from libdevice as before.
extern "C" {
    __device__ double exp(double);
    __device__ double log(double);
    __device__ double log1p(double);
    __device__ double expm1(double);
    __device__ double fabs(double);
    __device__ double erfc(double);
}

static constexpr double PIRLS_LOG_ETA_MIN = __PIRLS_LOG_ETA_MIN__;
static constexpr double PIRLS_LOG_ETA_MAX = __PIRLS_LOG_ETA_MAX__;

static constexpr unsigned int PIRLS_OK = 0u;
static constexpr unsigned int PIRLS_ETA_DOMAIN = 1u;
static constexpr unsigned int PIRLS_PRIOR_WEIGHT = 2u;
static constexpr unsigned int PIRLS_RESPONSE = 3u;
static constexpr unsigned int PIRLS_GAMMA_SHAPE = 4u;
static constexpr unsigned int PIRLS_INVERSE_LINK = 5u;
static constexpr unsigned int PIRLS_FISHER_WEIGHT = 6u;
static constexpr unsigned int PIRLS_OBSERVED_WEIGHT = 7u;
static constexpr unsigned int PIRLS_GRADIENT = 8u;
static constexpr unsigned int PIRLS_DEVIANCE = 9u;
static constexpr unsigned int PIRLS_FINAL_OUTPUT = 10u;

__device__ __forceinline__ void pirls_refuse(unsigned int* status, unsigned int code) {
    if (*status == PIRLS_OK) *status = code;
}

__device__ __forceinline__ bool pirls_log_eta_valid(double eta) {
    return eta >= PIRLS_LOG_ETA_MIN && eta <= PIRLS_LOG_ETA_MAX;
}

__device__ __forceinline__ double softplus(double x) {
    return (x > 0.0 ? x : 0.0) + log1p(exp(-fabs(x)));
}

__device__ __forceinline__ double expm1_minus_x(double x) {
    if (!isfinite(x)) return fabs(x);
    if (fabs(x) > 0.5) return expm1(x) - x;
    double term = 0.5 * x * x;
    double sum = term;
    double degree = 2.0;
    for (;;) {
        degree += 1.0;
        term *= x / degree;
        double next = sum + term;
        if (next == sum) return next;
        sum = next;
    }
}

__device__ __forceinline__ double log1p_minus_x(double x) {
    if (isnan(x) || x == INFINITY) return -x;
    if (fabs(x) > 0.5) return log1p(x) - x;
    double power = x * x;
    double sign = -1.0;
    double degree = 2.0;
    double sum = sign * power / degree;
    for (;;) {
        power *= x;
        sign = -sign;
        degree += 1.0;
        double next = sum + sign * power / degree;
        if (next == sum) return next;
        sum = next;
    }
}

__device__ __forceinline__ double logistic(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + exp(-x));
    double e = exp(x);
    return e / (1.0 + e);
}

__device__ __forceinline__ double bernoulli_kl_from_logits(double a, double b) {
    if (isnan(a) || isnan(b)) return NAN;
    if (a == b) return 0.0;
    if (a == -INFINITY) return softplus(b);
    if (a == INFINITY) return softplus(-b);
    if (isinf(b)) return INFINITY;
    double h = b - a;
    if (fabs(h) <= 0.5) {
        double p = a <= 0.0 ? logistic(a) : logistic(-a);
        double local_h = a <= 0.0 ? h : -h;
        double em1 = expm1(local_h);
        double x = p * em1;
        return log1p_minus_x(x) + p * expm1_minus_x(local_h);
    }
    double reference = a <= 0.0 ? a : -a;
    double target = a <= 0.0 ? b : -b;
    double half_exp = exp(0.5 * reference);
    double weighted_reference = (reference * half_exp) * half_exp;
    double weighted_target = (target * half_exp) * half_exp;
    return (weighted_reference - weighted_target) / (1.0 + half_exp * half_exp)
        + softplus(target) - softplus(reference);
}

__device__ __forceinline__ double bd0(double x, double m) {
    if (x == 0.0) return m;
    if (x == m) return 0.0;
    double hi = x > m ? x : m;
    double lo = x < m ? x : m;
    if (fabs(x - m) / hi < 0.2) {
        double v = ((x - m) / hi) / (1.0 + lo / hi);
        double sum = (x - m) * v;
        double term = 2.0 * (x * v);
        double v2 = v * v;
        double denominator = 3.0;
        for (;;) {
            term *= v2;
            double next = sum + term / denominator;
            if (next == sum) return next;
            sum = next;
            denominator += 2.0;
        }
    }
    return x * (log(x) - log(m)) + (m - x);
}

__device__ __forceinline__ double bernoulli_deviance(
    double y, double mu, double mu_bar, double w
) {
    return 2.0 * w * (bd0(y, mu) + bd0(1.0 - y, mu_bar));
}

__device__ __forceinline__ double logit_deviance(double y, double eta, double w) {
    double unit;
    if (y == 0.0) unit = softplus(eta);
    else if (y == 1.0) unit = softplus(-eta);
    else {
        double response_logit = log(y) - log1p(-y);
        unit = bernoulli_kl_from_logits(response_logit, eta);
    }
    return 2.0 * w * unit;
}

__device__ __forceinline__ double std_norm_cdf(double x) {
    return 0.5 * erfc(-x * 0.7071067811865475);
}

__device__ __forceinline__ double std_norm_pdf(double x) {
    return 0.3989422804014327 * exp(-0.5 * x * x);
}

__device__ __forceinline__ double positive_mul_div(double a, double b, double c) {
    double product = a * b;
    if (isfinite(product) && product > 0.0) {
        double value = product / c;
        if (isfinite(value) && value > 0.0) return value;
    }
    double quotient_a = a / c;
    if (isfinite(quotient_a) && quotient_a > 0.0) {
        double value = quotient_a * b;
        if (isfinite(value) && value > 0.0) return value;
    }
    double quotient_b = b / c;
    if (isfinite(quotient_b) && quotient_b > 0.0) {
        double value = quotient_b * a;
        if (isfinite(value) && value > 0.0) return value;
    }
    return product / c;
}

__device__ __forceinline__ double gamma_unit_deviance_near_one(double u) {
    if (fabs(u) > 0.125) return u - log1p(u);
    double power = u * u;
    double sum = 0.5 * power;
    for (int degree = 3; degree <= 32; ++degree) {
        power *= u;
        double term = power / (double)degree;
        double next = sum + ((degree & 1) ? -term : term);
        if (next == sum) break;
        sum = next;
    }
    return sum;
}

__device__ __forceinline__ double poisson_unit_deviance_near_one(double u) {
    if (fabs(u) > 0.125) return (1.0 + u) * log1p(u) - u;
    double power = u * u;
    double sum = 0.5 * power;
    for (int degree = 3; degree <= 32; ++degree) {
        power *= u;
        double coefficient = ((degree & 1) ? -1.0 : 1.0)
            / ((double)degree * (double)(degree - 1));
        double next = sum + coefficient * power;
        if (next == sum) break;
        sum = next;
    }
    return sum;
}

__device__ __forceinline__ bool pirls_outputs_finite(
    double mu, double grad_eta, double w_fisher, double w_hessian,
    double w_solver, double dev
) {
    return isfinite(mu) && isfinite(grad_eta) && isfinite(w_fisher)
        && isfinite(w_hessian) && isfinite(w_solver) && isfinite(dev);
}
"#
    .replace(
        "__PIRLS_LOG_ETA_MIN__",
        &format!("{:?}", crate::mixture_link::LOG_LINK_SOLVER_ETA_MIN),
    )
    .replace(
        "__PIRLS_LOG_ETA_MAX__",
        &format!("{:?}", crate::mixture_link::LOG_LINK_SOLVER_ETA_MAX),
    )
}

/// A source comment that names the curvature the kernel was compiled for.
#[cfg(target_os = "linux")]
#[inline]
fn curvature_tag(curvature: HessianCurvatureKind) -> &'static str {
    match curvature {
        HessianCurvatureKind::Fisher => "    // curvature: fisher\n",
        HessianCurvatureKind::Observed => "    // curvature: observed\n",
    }
}

#[cfg(target_os = "linux")]
fn poisson_log_body(curvature: HessianCurvatureKind) -> String {
    let tag = curvature_tag(curvature);
    format!(
        r#"{tag}    double mu = 0.0, grad_eta = 0.0, w_fisher = 0.0;
    double w_hessian = 0.0, w_solver = 0.0, dev = 0.0;
    if (!pirls_log_eta_valid(eta_i)) pirls_refuse(&status, PIRLS_ETA_DOMAIN);
    if (status == PIRLS_OK && !(isfinite(wp) && wp >= 0.0))
        pirls_refuse(&status, PIRLS_PRIOR_WEIGHT);
    if (status == PIRLS_OK && wp > 0.0 && !(isfinite(y_i) && y_i >= 0.0))
        pirls_refuse(&status, PIRLS_RESPONSE);
    if (status == PIRLS_OK) {{
        mu = exp(eta_i);
        if (!(isfinite(mu) && mu > 0.0)) pirls_refuse(&status, PIRLS_INVERSE_LINK);
    }}
    if (status == PIRLS_OK && wp > 0.0) {{
        w_fisher = wp * mu;
        if (!(isfinite(w_fisher) && w_fisher > 0.0))
            pirls_refuse(&status, PIRLS_FISHER_WEIGHT);
        if (status == PIRLS_OK) {{
            w_hessian = w_fisher;
            w_solver = w_hessian;
            grad_eta = wp * (y_i - mu);
            double u = (y_i - mu) / mu;
            double dev_base;
            if (y_i == 0.0) {{
                dev_base = w_fisher;
            }} else {{
                double scaled_unit = w_fisher * poisson_unit_deviance_near_one(u);
                if (isfinite(scaled_unit) && scaled_unit >= 0.0) {{
                    dev_base = scaled_unit;
                }} else {{
                    double weighted_y = positive_mul_div(w_fisher, y_i, mu);
                    dev_base = weighted_y * (log(y_i) - eta_i - 1.0) + w_fisher;
                }}
            }}
            if (!isfinite(grad_eta)) pirls_refuse(&status, PIRLS_GRADIENT);
            dev = 2.0 * dev_base;
            if (!isfinite(dev)) pirls_refuse(&status, PIRLS_DEVIANCE);
        }}
    }}
    if (status == PIRLS_OK && !pirls_outputs_finite(
            mu, grad_eta, w_fisher, w_hessian, w_solver, dev))
        pirls_refuse(&status, PIRLS_FINAL_OUTPUT);
"#
    )
}

#[cfg(target_os = "linux")]
fn gamma_log_body(curvature: HessianCurvatureKind) -> String {
    // `shape` is a kernel parameter (see `cuda_source_for`); the body reads it
    // directly. No local shadowing needed.
    let tag = curvature_tag(curvature);
    format!(
        r#"{tag}    double mu = 0.0, grad_eta = 0.0, w_fisher = 0.0;
    double w_hessian = 0.0, w_solver = 0.0, dev = 0.0;
    if (!pirls_log_eta_valid(eta_i)) pirls_refuse(&status, PIRLS_ETA_DOMAIN);
    if (status == PIRLS_OK && !(isfinite(shape) && shape > 0.0))
        pirls_refuse(&status, PIRLS_GAMMA_SHAPE);
    if (status == PIRLS_OK && !(isfinite(wp) && wp >= 0.0))
        pirls_refuse(&status, PIRLS_PRIOR_WEIGHT);
    if (status == PIRLS_OK && wp > 0.0 && !(isfinite(y_i) && y_i > 0.0))
        pirls_refuse(&status, PIRLS_RESPONSE);
    if (status == PIRLS_OK) {{
        mu = exp(eta_i);
        if (!(isfinite(mu) && mu > 0.0)) pirls_refuse(&status, PIRLS_INVERSE_LINK);
    }}
    if (status == PIRLS_OK && wp > 0.0) {{
        w_fisher = wp * shape;
        if (!(isfinite(w_fisher) && w_fisher > 0.0))
            pirls_refuse(&status, PIRLS_FISHER_WEIGHT);
#ifdef PIRLS_CURVATURE_OBSERVED
        double weighted_ratio_observed = positive_mul_div(w_fisher, y_i, mu);
        if (!(isfinite(weighted_ratio_observed) && weighted_ratio_observed > 0.0))
            pirls_refuse(&status, PIRLS_OBSERVED_WEIGHT);
        w_hessian = weighted_ratio_observed;
#else
        w_hessian = w_fisher;
#endif
        if (!isfinite(w_hessian)) pirls_refuse(&status, PIRLS_OBSERVED_WEIGHT);
        w_solver = w_hessian;
        double u = (y_i - mu) / mu;
        double scaled_unit = w_fisher * gamma_unit_deviance_near_one(u);
        bool need_weighted_ratio = !isfinite(u)
            || !(isfinite(scaled_unit) && scaled_unit >= 0.0);
        double weighted_ratio = 0.0;
#ifdef PIRLS_CURVATURE_OBSERVED
        weighted_ratio = weighted_ratio_observed;
#else
        if (need_weighted_ratio)
            weighted_ratio = positive_mul_div(w_fisher, y_i, mu);
#endif
        grad_eta = isfinite(u) ? w_fisher * u : weighted_ratio - w_fisher;
        double dev_base;
        if (isfinite(scaled_unit) && scaled_unit >= 0.0) {{
            dev_base = scaled_unit;
        }} else {{
            dev_base = weighted_ratio - w_fisher * (1.0 + log(y_i) - eta_i);
        }}
        if (!isfinite(grad_eta)) pirls_refuse(&status, PIRLS_GRADIENT);
        dev = 2.0 * dev_base;
        if (!isfinite(dev)) pirls_refuse(&status, PIRLS_DEVIANCE);
    }}
    if (status == PIRLS_OK && !pirls_outputs_finite(
            mu, grad_eta, w_fisher, w_hessian, w_solver, dev))
        pirls_refuse(&status, PIRLS_FINAL_OUTPUT);
"#
    )
}

#[cfg(target_os = "linux")]
fn bernoulli_logit_body(curvature: HessianCurvatureKind) -> String {
    let tag = curvature_tag(curvature);
    format!(
        r#"{tag}    double mu = 0.0, grad_eta = 0.0, w_fisher = 0.0;
    double w_hessian = 0.0, w_solver = 0.0, dev = 0.0;
    if (!isfinite(eta_i)) pirls_refuse(&status, PIRLS_ETA_DOMAIN);
    if (status == PIRLS_OK && !(isfinite(wp) && wp >= 0.0))
        pirls_refuse(&status, PIRLS_PRIOR_WEIGHT);
    if (status == PIRLS_OK && wp > 0.0
            && !(isfinite(y_i) && y_i >= 0.0 && y_i <= 1.0))
        pirls_refuse(&status, PIRLS_RESPONSE);
    double tail = exp(-fabs(eta_i));
    double denom = 1.0 + tail;
    double dmu_deta = tail / (denom * denom);
    if (status == PIRLS_OK) {{
        mu = eta_i >= 0.0 ? 1.0 / denom : tail / denom;
        if (!(isfinite(mu) && mu >= 0.0 && mu <= 1.0
                && isfinite(dmu_deta) && dmu_deta >= 0.0))
            pirls_refuse(&status, PIRLS_INVERSE_LINK);
    }}
    if (status == PIRLS_OK && wp > 0.0) {{
        double residual;
        if (eta_i >= 0.0) {{
            double one_minus_mu = tail / denom;
            residual = y_i == 1.0 ? one_minus_mu : (y_i - 1.0) + one_minus_mu;
        }} else {{
            residual = y_i - mu;
        }}
        w_fisher = wp * dmu_deta;
        // A saturated row (mu' rounded to zero past |eta| ~ 745.13) whose
        // residual rounded to zero with it is the analytic zero-weight limit.
        bool saturated_consistent = dmu_deta == 0.0 && residual == 0.0;
        if (!(isfinite(w_fisher) && (w_fisher > 0.0 || saturated_consistent)))
            pirls_refuse(&status, PIRLS_FISHER_WEIGHT);
        w_hessian = w_fisher;
        w_solver = w_hessian;
        grad_eta = wp * residual;
        if (!isfinite(grad_eta)) pirls_refuse(&status, PIRLS_GRADIENT);
        dev = logit_deviance(y_i, eta_i, wp);
        if (!isfinite(dev)) pirls_refuse(&status, PIRLS_DEVIANCE);
    }}
    if (status == PIRLS_OK && !pirls_outputs_finite(
            mu, grad_eta, w_fisher, w_hessian, w_solver, dev))
        pirls_refuse(&status, PIRLS_FINAL_OUTPUT);
"#
    )
}

/// The rows of a non-canonical Bernoulli link, taken from the link's
/// log-probability jet (gam#3329): `a = log μ` and `b = log(1 − μ)` with their
/// first two η-derivatives, and both probabilities `μ` and `μ̄ = 1 − μ`, each
/// formed directly by the link so neither is the other's rounded complement.
/// For a response `y` the row log-likelihood is `y a + (1 − y) b`, so
///
/// - score `∂ℓ/∂η = y a' + (1 − y) b'`,
/// - Fisher weight `μ a'² + μ̄ b'²`,
/// - observed weight `−(y a'' + (1 − y) b'')`,
///
/// and no variance `μ(1 − μ)` divides anything. The jet is defined wherever
/// both probabilities are positive; the link body refuses the row with
/// `PIRLS_INVERSE_LINK` exactly where one of them underflows.
#[cfg(target_os = "linux")]
fn bernoulli_log_jet_rows(tag: &str, link_jet: &str) -> String {
    format!(
        r#"{tag}    double mu = 0.0, grad_eta = 0.0, w_fisher = 0.0;
    double w_hessian = 0.0, w_solver = 0.0, dev = 0.0;
    if (!isfinite(eta_i)) pirls_refuse(&status, PIRLS_ETA_DOMAIN);
    if (status == PIRLS_OK && !(isfinite(wp) && wp >= 0.0))
        pirls_refuse(&status, PIRLS_PRIOR_WEIGHT);
    if (status == PIRLS_OK && wp > 0.0
            && !(isfinite(y_i) && y_i >= 0.0 && y_i <= 1.0))
        pirls_refuse(&status, PIRLS_RESPONSE);
    double mu_bar = 0.0, a1 = 0.0, a2 = 0.0, b1 = 0.0, b2 = 0.0;
    if (status == PIRLS_OK) {{
{link_jet}        if (!(mu > 0.0 && mu_bar > 0.0 && isfinite(a1) && isfinite(a2)
                && isfinite(b1) && isfinite(b2)))
            pirls_refuse(&status, PIRLS_INVERSE_LINK);
    }}
    if (status == PIRLS_OK && wp > 0.0) {{
        double fisher_per_prior = mu * a1 * a1 + mu_bar * b1 * b1;
        w_fisher = wp * fisher_per_prior;
        if (!(isfinite(fisher_per_prior) && fisher_per_prior > 0.0
                && isfinite(w_fisher) && w_fisher > 0.0))
            pirls_refuse(&status, PIRLS_FISHER_WEIGHT);
#ifdef PIRLS_CURVATURE_OBSERVED
        w_hessian = -wp * (y_i * a2 + (1.0 - y_i) * b2);
#else
        w_hessian = w_fisher;
#endif
        if (!isfinite(w_hessian)) pirls_refuse(&status, PIRLS_OBSERVED_WEIGHT);
        w_solver = w_hessian;
        grad_eta = wp * (y_i * a1 + (1.0 - y_i) * b1);
        if (!isfinite(grad_eta)) pirls_refuse(&status, PIRLS_GRADIENT);
        dev = bernoulli_deviance(y_i, mu, mu_bar, wp);
        if (!isfinite(dev)) pirls_refuse(&status, PIRLS_DEVIANCE);
    }}
    if (status == PIRLS_OK && !pirls_outputs_finite(
            mu, grad_eta, w_fisher, w_hessian, w_solver, dev))
        pirls_refuse(&status, PIRLS_FINAL_OUTPUT);
"#
    )
}

/// Probit's log-probability jet: `μ = Φ(η)` and `μ̄ = Φ(−η)`, each from
/// `erfc` on its own tail, the reverse and forward Mills ratios `a' = φ/Φ(η)`
/// and `b' = −φ/Φ(−η)`, and, from `φ' = −ηφ`, `a'' = −a'(η + a')` and
/// `b'' = −b'(η + b')`.
#[cfg(target_os = "linux")]
fn bernoulli_probit_body(curvature: HessianCurvatureKind) -> String {
    bernoulli_log_jet_rows(
        curvature_tag(curvature),
        r#"        mu = std_norm_cdf(eta_i);
        mu_bar = std_norm_cdf(-eta_i);
        double density = std_norm_pdf(eta_i);
        a1 = density / mu;
        b1 = -density / mu_bar;
        a2 = -a1 * (eta_i + a1);
        b2 = -b1 * (eta_i + b1);
"#,
    )
}

/// Complementary log-log's log-probability jet. With `t = e^η`,
/// `b = log μ̄ = −t` exactly, so `b' = b'' = −t`; `μ = −expm1(−t)`,
/// `a' = t μ̄ / μ`, and `a'' = a'((1 − a') − t)`. The gap
/// `1 − a' = (1 − (1 + t)e^{−t}) / μ` is summed from `e^{−t}·(e^t − 1 − t)`
/// inside the radius where `expm1_minus_x` sums its series, so it does not
/// cancel as `t → 0`, and read as `μ − t μ̄` beyond it, where the two terms
/// cancel by less than a factor of 8 (at `t = 1/2`) and by less further out.
#[cfg(target_os = "linux")]
fn bernoulli_cloglog_body(curvature: HessianCurvatureKind) -> String {
    bernoulli_log_jet_rows(
        curvature_tag(curvature),
        r#"        double t = exp(eta_i);
        mu = -expm1(-t);
        mu_bar = exp(-t);
        double gap = t <= 0.5 ? mu_bar * expm1_minus_x(t) : mu - t * mu_bar;
        a1 = t * mu_bar / mu;
        a2 = a1 * (gap / mu - t);
        b1 = -t;
        b2 = -t;
"#,
    )
}

// ────────────────────────────────────────────────────────────────────────
// solve-row CUDA source (4-output variant)
// ────────────────────────────────────────────────────────────────────────

/// Build the solve-row CUDA source for `(family, curvature)`.
///
/// The kernel has a reduced signature:
///   `(int n, const f64* eta, const f64* y, const f64* prior_w,
///     f64* grad_eta_out, f64* w_solver_out, f64* deviance_out, u32* status_out)`
///
/// It executes the same per-family math as `cuda_source_for` but skips the
/// `mu` and `w_hessian` stores, reducing
/// both bandwidth and L1/register pressure in the hot Newton iteration.
#[cfg(target_os = "linux")]
fn solve_row_source_for(family: PirlsRowFamily, curvature: HessianCurvatureKind) -> String {
    let body = match family {
        PirlsRowFamily::PoissonLog => poisson_log_body(curvature),
        PirlsRowFamily::GammaLog => gamma_log_body(curvature),
        PirlsRowFamily::BernoulliLogit => bernoulli_logit_body(curvature),
        PirlsRowFamily::BernoulliProbit => bernoulli_probit_body(curvature),
        PirlsRowFamily::BernoulliCLogLog => bernoulli_cloglog_body(curvature),
    };
    let kernel_name = family.solve_kernel_name();
    let curvature_define = match curvature {
        HessianCurvatureKind::Fisher => "#define PIRLS_CURVATURE_FISHER 1",
        HessianCurvatureKind::Observed => "#define PIRLS_CURVATURE_OBSERVED 1",
    };
    // GammaLog solve kernel also takes `double shape` after `prior_w`.
    let shape_param = if matches!(family, PirlsRowFamily::GammaLog) {
        "    double         shape,\n"
    } else {
        ""
    };
    format!(
        r#"
{curvature_define}
{prolog}

extern "C" __global__ void {kernel_name}(
    int            n,
    const double* __restrict__ eta,
    const double* __restrict__ y,
    const double* __restrict__ prior_w,
{shape_param}    double* __restrict__ grad_eta_out,
    double* __restrict__ w_solver_out,
    double* __restrict__ deviance_out,
    unsigned int* __restrict__ status_out
) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int status = PIRLS_OK;
    double eta_i = eta[i];
    double y_i = y[i];
    double wp = prior_w[i];
{body}
    if (status == PIRLS_OK) {{
        grad_eta_out[i] = grad_eta;
        w_solver_out[i] = w_solver;
        deviance_out[i] = dev;
    }}
    status_out[i] = status;
}}
"#,
        prolog = common_device_prolog(),
    )
}

// ────────────────────────────────────────────────────────────────────────
// alpha-ladder CUDA source (fused all-alpha candidate-objective kernel)
// ────────────────────────────────────────────────────────────────────────

/// The `ALPHA_LADDER_LEN` step sizes of the ladder, as the kernel source declares them.
#[cfg(target_os = "linux")]
const ALPHA_LADDER_CUDA_ARRAY: &str =
    "__constant__ double PIRLS_ALPHAS[7] = {1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625};";

/// Build the fused alpha-ladder CUDA source for `(family, curvature)`.
///
/// Grid layout: `grid = (row_blocks, ALPHA_LADDER_LEN, 1)`.
///   - `blockIdx.y` selects the alpha slot `k`.
///   - `blockIdx.x * blockDim.x + threadIdx.x` selects row `i`.
///
/// Each thread evaluates `eta_trial = eta[i] + PIRLS_ALPHAS[k] * xd[i]`,
/// runs the per-family deviance math, and atomically adds to
/// `objective_out[k]` (double-precision atomic add) and writes the exact row
/// code to `status_out[k*n+i]`.
///
/// The kernel signature is:
///   `(int n, const f64* eta, const f64* xd, const f64* y, const f64* prior_w,
///     f64* objective_out, u32* status_out)`
#[cfg(target_os = "linux")]
fn ladder_source_for(family: PirlsRowFamily, curvature: HessianCurvatureKind) -> String {
    let body = match family {
        PirlsRowFamily::PoissonLog => poisson_log_body(curvature),
        PirlsRowFamily::GammaLog => gamma_log_body(curvature),
        PirlsRowFamily::BernoulliLogit => bernoulli_logit_body(curvature),
        PirlsRowFamily::BernoulliProbit => bernoulli_probit_body(curvature),
        PirlsRowFamily::BernoulliCLogLog => bernoulli_cloglog_body(curvature),
    };
    let kernel_name = family.ladder_kernel_name();
    let curvature_define = match curvature {
        HessianCurvatureKind::Fisher => "#define PIRLS_CURVATURE_FISHER 1",
        HessianCurvatureKind::Observed => "#define PIRLS_CURVATURE_OBSERVED 1",
    };
    // The body uses the name `eta_i` for the exact trial linear predictor.
    // For the ladder we substitute `eta[i] + alpha * xd[i]` as the trial eta,
    // so we define `eta_i` before the body runs. The body's own local variable
    // GammaLog ladder kernel also takes `double shape` after `prior_w`.
    let shape_param = if matches!(family, PirlsRowFamily::GammaLog) {
        "    double         shape,\n"
    } else {
        ""
    };
    format!(
        r#"
{curvature_define}
{prolog}
{alphas}

extern "C" __global__ void {kernel_name}(
    int            n,
    const double* __restrict__ eta,
    const double* __restrict__ xd,
    const double* __restrict__ y,
    const double* __restrict__ prior_w,
{shape_param}    double* __restrict__ objective_out,
    unsigned int* __restrict__ status_out
) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = (int)blockIdx.y;
    if (i >= n) return;
    unsigned int status = PIRLS_OK;
    double alpha = PIRLS_ALPHAS[k];
    double eta_i = eta[i] + alpha * xd[i];
    double y_i = y[i];
    double wp = prior_w[i];
{body}
    if (status == PIRLS_OK) atomicAdd(&objective_out[k], dev);
    status_out[k * n + i] = status;
}}
"#,
        prolog = common_device_prolog(),
        alphas = ALPHA_LADDER_CUDA_ARRAY,
    )
}

// ────────────────────────────────────────────────────────────────────────
// Tests
// ────────────────────────────────────────────────────────────────────────

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use gam_problem::{
        GlmLikelihoodSpec, InverseLink, LikelihoodScaleMetadata, LikelihoodSpec, ResponseFamily,
        StandardLink,
    };

    fn row_model(
        response: ResponseFamily,
        link: StandardLink,
        scale: LikelihoodScaleMetadata,
    ) -> Option<PirlsRowModel> {
        let link = InverseLink::Standard(link);
        let likelihood = GlmLikelihoodSpec {
            spec: LikelihoodSpec::new(response, link.clone()),
            scale,
        };
        PirlsRowModel::for_likelihood(&likelihood, &link).expect("a resolvable scale")
    }

    /// The Laplace criterion is exact only on the observed information, which differs from the Fisher
    /// information on every non-canonical link, Gamma-log included.
    #[test]
    fn non_canonical_links_request_observed_curvature() {
        use HessianCurvatureKind::{Fisher, Observed};
        let unit = LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 };
        let binomial = ResponseFamily::Binomial;
        for (response, link, scale, family, curvature, gamma_shape) in [
            (
                binomial.clone(),
                StandardLink::Logit,
                unit.clone(),
                PirlsRowFamily::BernoulliLogit,
                Fisher,
                None,
            ),
            (
                binomial.clone(),
                StandardLink::Probit,
                unit.clone(),
                PirlsRowFamily::BernoulliProbit,
                Observed,
                None,
            ),
            (
                binomial,
                StandardLink::CLogLog,
                unit.clone(),
                PirlsRowFamily::BernoulliCLogLog,
                Observed,
                None,
            ),
            (
                ResponseFamily::Poisson,
                StandardLink::Log,
                unit,
                PirlsRowFamily::PoissonLog,
                Fisher,
                None,
            ),
            (
                ResponseFamily::Gamma,
                StandardLink::Log,
                LikelihoodScaleMetadata::FixedGammaShape { shape: 2.5 },
                PirlsRowFamily::GammaLog,
                Observed,
                Some(2.5),
            ),
        ] {
            assert_eq!(
                row_model(response, link, scale),
                Some(PirlsRowModel {
                    family,
                    curvature,
                    gamma_shape
                })
            );
        }
    }

    /// The CPU loop re-estimates a Gamma shape at the converged predictor, which the device loop does not.
    #[test]
    fn an_estimated_gamma_shape_and_a_link_without_a_kernel_stay_on_the_cpu() {
        for (response, link, scale) in [
            (
                ResponseFamily::Gamma,
                StandardLink::Log,
                LikelihoodScaleMetadata::EstimatedGammaShape { shape: 2.5 },
            ),
            (
                ResponseFamily::Gaussian,
                StandardLink::Identity,
                LikelihoodScaleMetadata::ProfiledGaussian,
            ),
            (
                ResponseFamily::Poisson,
                StandardLink::Identity,
                LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
            ),
        ] {
            assert_eq!(row_model(response, link, scale), None);
        }
    }

    #[test]
    fn generated_sources_have_one_exact_unprojected_contract() {
        let forbidden = [
            "clamp_eta",
            "ETA_CLAMP",
            "MU_FLOOR",
            "W_SOLVER_FLOOR",
            "fmax(",
            "fmin(",
            "flags",
            "1e-12",
            "1e-10",
        ];
        for family in PirlsRowFamily::ALL {
            for curvature in [HessianCurvatureKind::Fisher, HessianCurvatureKind::Observed] {
                for source in [
                    solve_row_source_for(family, curvature),
                    ladder_source_for(family, curvature),
                ] {
                    for token in forbidden {
                        assert!(!source.contains(token), "{family:?}/{curvature:?}: {token}");
                    }
                    assert!(source.contains("w_solver = w_hessian"));
                    assert!(source.contains("status == PIRLS_OK"));
                }
            }
        }
        let ladder = ladder_source_for(PirlsRowFamily::PoissonLog, HessianCurvatureKind::Fisher);
        assert!(ladder.contains("status_out[k * n + i] = status"));
    }
}
