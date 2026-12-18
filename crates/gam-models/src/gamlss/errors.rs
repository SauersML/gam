use super::*;
use gam_math::special::scaled_positive_product_quotient;

/// Typed errors surfaced from this module's helpers and family
/// implementations. The `Display` impl writes the carried `reason` verbatim,
/// so callers that historically returned `Result<_, String>` keep their
/// user-visible text byte-for-byte identical after coercion via the
/// `From<GamlssError> for String` impl below.
#[derive(Debug)]
pub enum GamlssError {
    /// Shape, length, row, or column mismatches between matrices,
    /// vectors, specs, or block configurations.
    DimensionMismatch { reason: String },
    /// Generic input validation that doesn't fit a more specific
    /// variant (e.g. positivity-of-response checks, shape parameter
    /// must be finite > 0).
    InvalidInput { reason: String },
    /// Non-finite values discovered in inputs, coefficients, seeds,
    /// or intermediate quantities required to remain finite.
    NonFinite { reason: String },
    /// A model configuration or feature combination is not supported
    /// by the requested family / link / engine (e.g. identity link on
    /// a binomial mean-wiggle family, unexpected design-map variant).
    UnsupportedConfiguration { reason: String },
    /// Bound, range, monotonicity, or sign constraints violated by
    /// supplied parameters or coefficients.
    ConstraintViolation { reason: String },
    /// Numerical failures during inner solves, integration, or
    /// optimization (invalid probabilities, non-finite log-likelihood,
    /// invalid λ, divergence).
    NumericalFailure { reason: String },
    /// A finite predictor/input produced a row likelihood or fitting-geometry
    /// quantity that cannot be represented by `f64`.  This is deliberately a
    /// typed refusal: changing the predictor, response, or curvature with a
    /// clamp/floor would fit a different objective.
    RowGeometryUnrepresentable {
        row: usize,
        quantity: &'static str,
        eta: f64,
        value: f64,
    },
}

impl GamlssError {
    /// A per-row quantity that could not be represented in `f64` at linear
    /// predictor `eta`, rendered into the `String` error channel the GAMLSS
    /// families report through. The one constructor for
    /// [`Self::RowGeometryUnrepresentable`] (#2470).
    #[must_use]
    pub(crate) fn row_geometry_unrepresentable(
        row: usize,
        quantity: &'static str,
        eta: f64,
        value: f64,
    ) -> String {
        Self::RowGeometryUnrepresentable {
            row,
            quantity,
            eta,
            value,
        }
        .into()
    }
}

impl std::fmt::Display for GamlssError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DimensionMismatch { reason }
            | Self::InvalidInput { reason }
            | Self::NonFinite { reason }
            | Self::UnsupportedConfiguration { reason }
            | Self::ConstraintViolation { reason }
            | Self::NumericalFailure { reason } => f.write_str(reason),
            Self::RowGeometryUnrepresentable {
                row,
                quantity,
                eta,
                value,
            } => write!(
                f,
                "GAMLSS row geometry is not representable at row {row}: {quantity} evaluated from eta={eta:?} produced {value:?}"
            ),
        }
    }
}

impl std::error::Error for GamlssError {}

impl From<GamlssError> for String {
    fn from(err: GamlssError) -> String {
        err.to_string()
    }
}

impl From<crate::block_layout::block_count::BlockCountMismatch> for GamlssError {
    fn from(err: crate::block_layout::block_count::BlockCountMismatch) -> GamlssError {
        GamlssError::DimensionMismatch {
            reason: err.message(),
        }
    }
}

pub(crate) fn exact_design_row_chunks(
    n: usize,
    p: usize,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    // Imported, not transcribed (#2704).
    const TARGET_BYTES: usize = gam_runtime::resource::LIBRARY_ROW_CHUNK_TARGET_BYTES;
    const MIN_ROWS: usize = 512;
    const MAX_ROWS: usize = 131_072;
    let rows = (TARGET_BYTES / (p.max(1) * 8))
        .clamp(MIN_ROWS, MAX_ROWS)
        .min(n.max(1));
    (0..n)
        .step_by(rows)
        .map(move |start| start..(start + rows).min(n))
}

#[inline]
pub(crate) fn logb_dlog_sigma_deta(sigma: f64, d_sigma_deta: f64) -> f64 {
    d_sigma_deta / sigma
}

#[inline]
pub(crate) fn scaled_signed_product3(a: f64, b: f64, c: f64) -> f64 {
    if a == 0.0 || b == 0.0 || c == 0.0 {
        return 0.0;
    }
    let sign = a.signum() * b.signum() * c.signum();
    sign * scaled_positive_product_quotient(a.abs(), b.abs(), c.abs(), 1.0)
}

#[derive(Clone, Copy)]
pub(crate) struct GaussianDiagonalRowKernel {
    pub(crate) log_likelihood: f64,
    pub(crate) location_working_weight: f64,
    /// The location block's IRLS working response for this row. Under the
    /// identity location link this is `y`, except on a zero-weight row, where it
    /// is the row's own location predictor: a zero-weight row must be inert in
    /// EVERY channel of the working set, not only in its weight. The log-sigma
    /// channel below has always neutralized this way; the location channel was
    /// assembled at the call site as `y` wholesale and did not.
    pub(crate) location_working_response: f64,
    pub(crate) log_sigma_working_weight: f64,
    pub(crate) log_sigma_working_response: f64,
    pub(crate) standardized_residual: f64,
    pub(crate) inv_sigma: f64,
    pub(crate) kappa: f64,
}

#[inline]
pub(crate) fn gaussian_diagonal_row_kernel(
    row: usize,
    y: f64,
    location_eta: f64,
    eta_log_sigma: f64,
    obs_weight: f64,
    sigma_floor: f64,
    ln2pi: f64,
) -> Result<GaussianDiagonalRowKernel, String> {
    if !y.is_finite() || !location_eta.is_finite() || !eta_log_sigma.is_finite() {
        return Err(GamlssError::NonFinite {
            reason: format!(
                "Gaussian location-scale requires finite row inputs at row {row}: y={y}, eta_mu={location_eta}, eta_log_sigma={eta_log_sigma}"
            ),
        }
        .into());
    }
    if !obs_weight.is_finite() || obs_weight < 0.0 {
        return Err(GamlssError::InvalidInput {
            reason: format!(
                "Gaussian location-scale requires finite non-negative weights; weight[{row}]={obs_weight}"
            ),
        }
        .into());
    }
    if !(sigma_floor.is_finite() && sigma_floor > 0.0) {
        return Err(GamlssError::InvalidInput {
            reason: format!(
                "Gaussian location-scale requires a finite positive σ floor; got {sigma_floor}"
            ),
        }
        .into());
    }
    if obs_weight == 0.0 {
        return Ok(GaussianDiagonalRowKernel {
            log_likelihood: 0.0,
            location_working_weight: 0.0,
            location_working_response: location_eta,
            log_sigma_working_weight: 0.0,
            log_sigma_working_response: eta_log_sigma,
            standardized_residual: 0.0,
            inv_sigma: 0.0,
            kappa: 0.0,
        });
    }

    // logb noise link σ = b + exp(η), with `b = sigma_floor` the fit's
    // measurement-resolution bound (`gaussian_resolution_sigma_floor`), bounds
    // σ ≥ b > 0 by construction, so the
    // Gaussian location-scale objective ½Σ(y−μ)²/σ² + Σlog σ is bounded below
    // for any finite data. Its working weight 1/σ² is bounded by 1/b², so
    // H_μμ has bounded condition number — no after-the-fact floor or cap is
    // needed (the previous (1e-12, 1e24) clamp was a numerical bandaid for the
    // pure-exp link's σ→0 singularity and is structurally unnecessary here).
    // ApproxKind: Exact — working weight analytically bounded in (0, 1/b²].
    let SigmaJet1 { sigma, d1 } = logb_sigma_jet1_scalar(sigma_floor, eta_log_sigma);
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(GamlssError::row_geometry_unrepresentable(row, "Gaussian scale link", eta_log_sigma, sigma));
    }
    let kappa = logb_dlog_sigma_deta(sigma, d1);
    if !kappa.is_finite() || kappa <= 0.0 || kappa > 1.0 {
        return Err(GamlssError::row_geometry_unrepresentable(row, "Gaussian log-scale link derivative", eta_log_sigma, kappa));
    }
    let inv_sigma = sigma.recip();
    let location_working_weight =
        scaled_positive_product_quotient(obs_weight, inv_sigma, inv_sigma, 1.0);
    if !location_working_weight.is_finite() || location_working_weight <= 0.0 {
        return Err(GamlssError::row_geometry_unrepresentable(row, "Gaussian location Fisher information", location_eta, location_working_weight));
    }

    // Form (y-mu)/sigma without overflowing the subtraction. Same-sign finite
    // inputs cannot overflow on subtraction; opposite-sign inputs can, and in
    // that case separately scaling both terms is exact enough to expose whether
    // the final quotient is representable.
    let residual = y - location_eta;
    let standardized_residual = if residual.is_finite() {
        residual / sigma
    } else {
        y / sigma - location_eta / sigma
    };
    let standardized_residual_sq = standardized_residual * standardized_residual;
    if !standardized_residual.is_finite() || !standardized_residual_sq.is_finite() {
        return Err(GamlssError::row_geometry_unrepresentable(row, "Gaussian standardized residual squared", location_eta, standardized_residual_sq));
    }
    let joint_n = if standardized_residual == 0.0 {
        0.0
    } else {
        scaled_positive_product_quotient(
            obs_weight,
            standardized_residual.abs(),
            standardized_residual.abs(),
            1.0,
        )
    };
    let joint_m = if standardized_residual == 0.0 {
        0.0
    } else {
        scaled_signed_product3(obs_weight, standardized_residual, inv_sigma)
    };
    let log_sigma_working_weight = scaled_positive_product_quotient(obs_weight, kappa, kappa, 0.5);
    if !log_sigma_working_weight.is_finite() || log_sigma_working_weight <= 0.0 {
        return Err(GamlssError::row_geometry_unrepresentable(row, "Gaussian log-scale Fisher information", eta_log_sigma, log_sigma_working_weight));
    }
    let log_sigma_step = (standardized_residual_sq - 1.0) / (2.0 * kappa);
    let log_sigma_working_response = eta_log_sigma + log_sigma_step;
    if !log_sigma_working_response.is_finite() {
        return Err(GamlssError::row_geometry_unrepresentable(row, "Gaussian log-scale working response", eta_log_sigma, log_sigma_working_response));
    }
    let likelihood_core = standardized_residual_sq + ln2pi + 2.0 * sigma.ln();
    let log_likelihood = if likelihood_core == 0.0 {
        0.0
    } else {
        -scaled_signed_product3(0.5, obs_weight, likelihood_core)
    };
    if !log_likelihood.is_finite() || !joint_m.is_finite() || !joint_n.is_finite() {
        let (quantity, value) = if !log_likelihood.is_finite() {
            ("Gaussian row log likelihood", log_likelihood)
        } else if !joint_m.is_finite() {
            ("Gaussian location score", joint_m)
        } else {
            ("Gaussian squared standardized residual weight", joint_n)
        };
        return Err(GamlssError::row_geometry_unrepresentable(row, quantity, eta_log_sigma, value));
    }
    Ok(GaussianDiagonalRowKernel {
        log_likelihood,
        location_working_weight,
        // Identity location link: z = eta + (y - mu)/g'(mu) = y exactly.
        location_working_response: y,
        log_sigma_working_weight,
        log_sigma_working_response,
        standardized_residual,
        inv_sigma,
        kappa,
    })
}

/// Every row at the location `location(i)`, in row order. Of several rows that fail, the first is
/// reported, whatever the number of threads.
pub(crate) fn gaussian_diagonal_rows(
    y: &Array1<f64>,
    location: impl Fn(usize) -> f64 + Sync,
    eta_log_sigma: &Array1<f64>,
    weights: &Array1<f64>,
    sigma_floor: f64,
) -> Result<Vec<GaussianDiagonalRowKernel>, String> {
    let ln2pi = (2.0 * std::f64::consts::PI).ln();
    let rows: Vec<Result<GaussianDiagonalRowKernel, String>> = (0..y.len())
        .into_par_iter()
        .map(|i| {
            let (eta, weight) = (eta_log_sigma[i], weights[i]);
            gaussian_diagonal_row_kernel(i, y[i], location(i), eta, weight, sigma_floor, ln2pi)
        })
        .collect();
    rows.into_iter().collect()
}

/// The log-likelihood of `rows`, summed in row order.
pub(crate) fn gaussian_rows_log_likelihood(
    rows: &[GaussianDiagonalRowKernel],
    eta_log_sigma: &Array1<f64>,
) -> Result<f64, String> {
    let mut sum = 0.0;
    for (i, row) in rows.iter().enumerate() {
        sum += row.log_likelihood;
        if !sum.is_finite() {
            let quantity = "Gaussian cumulative log likelihood";
            return Err(GamlssError::row_geometry_unrepresentable(i, quantity, eta_log_sigma[i], sum));
        }
    }
    Ok(sum)
}
