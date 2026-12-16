//! Multiresolution residual cascade for scattered 2-3D smooths at large n (#1032).
//! Siblings: the 1-D scan in [`crate::spline_scan`] and the 2-D grid in
//! [`gam_terms::grid_spline_2d`].
//!
//! Model. In metric-scaled coordinates `z = diag(metric)·x` the smooth is
//!   `f(z) = P(z)'γ + Σ_l Σ_j c_{l,j} · φ(|z − ξ_{l,j}|/δ_l)`:
//! an unpenalized linear polynomial layer plus, per level `l`, Wendland bumps
//! `φ(r) = (1−r)₊⁴(4r+1)` of support radius `δ_l = OVERLAP·h_l` on the new centers
//! of a nested net with covering radius `h_l = h₀·2^{−l}`. The coefficients are
//! independent a priori, `c_{l,j} ~ N(0, τ²·4^{−l(s−d/2)})`. On quasi-uniform nested
//! nets this diagonal prior norm is equivalent to the Sobolev-`s` seminorm
//! (Narcowich–Ward, Le Gia–Wendland) for `d/2 < s ≤ (d+3)/2`.
//!
//! Fit. With `W = diag(w)`, `λ = σ²/τ²` and the diagonal prior precision `D` (zero on
//! the polynomial layer), the posterior mode solves `(X'WX + λD)c = X'Wy`. A row of `X`
//! touches a bounded number of bumps per level, so the system is sparse. One exact
//! Cholesky factor serves the coefficients, the log-determinant and the variance of
//! every prediction. Rows at equal coordinates enter as one site, and the right-hand side
//! is taken around the least-squares fit of the polynomial layer: neither changes the
//! solution, and both keep the sums free of rounding that grows with the number of rows
//! or the size of the response.
//!
//! REML. λ maximizes the restricted likelihood with σ² profiled out,
//!   `ℓ_R(λ) = −½[log|X'WX+λD| − log|λD|₊ + (n−d−1)·log σ̂²(λ)] + const`.
//! Eliminating the polynomial layer and whitening by `D` leaves the Schur complement
//! `B = VΘV'`. In its eigenbasis the determinant is `Σ log(1+θ_i/λ)` and the residual is
//! `anchor − Σ p_i²/(θ_i+λ)`, with the polynomial layer's own residual as the anchor, so
//! the score is a sum over modes at every λ. Interval arithmetic on that sum
//! ([`AffineRemlProfile`]) encloses the score and its derivatives over whole λ cells, and
//! the search certifies the global maximum. The eigenvalues are computed once per design;
//! their memory bounds the widest design that λ can be selected for
//! ([`CERTIFIED_SPECTRUM_MAX`]).
//!
//! Refinement. One more level is warranted when the restricted likelihood of the design
//! with every candidate center appended, at the same λ, is higher (#2759). Appending
//! columns lowers the penalized residual by `gain` and multiplies the likelihood's Occam
//! factor by `exp(−occam/2)`, and
//!   `2·Δℓ_R = (n−d−1)·log(rss/(rss − gain)) − occam`,
//! so the break-even gain `rss·(1 − e^{−occam/(n−d−1)})` is what the level's own
//! dimension costs; no tolerance is chosen. The cascade adds levels until the likelihood
//! stops rising or the net offers no new center. A capacity limits the number of columns.
//! A level that is wider takes the candidates with the largest gradient (#2700), and a
//! cascade whose likelihood still rises at the limit is a typed refusal, never a fit.
//!
//! Gaps. Levels wider than a gap in the data bridge it; finer bumps inside it carry no
//! data and keep their prior variance, so the variance grows into the gap.

use std::collections::HashMap;
use std::sync::Arc;

use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use gam_linalg::packed_symmetric_spectrum::{
    packed_symmetric_spectrum_with_probe, packed_upper_len, packed_upper_row_offset,
};
use gam_linalg::sparse_exact::{
    SparseExactFactor, SparseFactorPlan, factorize_sparse_spd_strict, logdet_from_factor,
    solve_sparse_spd,
};
use gam_math::score_opt::{
    AffineRemlProfile, ClosedInterval, ScoreOptimumLocation, ScoreSearchError,
    certified_ln_positive,
};
use gam_terms::grid_spline_2d::{chol_solve, cholesky_logdet};
use ndarray::{Array1, ArrayView1};

/// Bump support radius as a multiple of the level's covering radius. Centers of one
/// level are at least one covering radius apart, which bounds the bumps over a point.
const OVERLAP: f64 = 2.0;
/// Root covering radius as a fraction of the largest scaled axis range.
const H0_FRACTION: f64 = 0.5;
/// Levels of the cascade before the first refinement comparison.
const INITIAL_LEVELS: usize = 3;
/// Most levels of a cascade: the finest radius is 2^15 times smaller than the root's.
const MAX_LEVELS: usize = 16;
/// Most centers over all levels.
const MAX_CENTERS: usize = 200_000;
/// Largest ratio of two scaled axis ranges. The shorter axis is resolved only once the
/// radius has shrunk to its range, and the refinement looks one level ahead: far above
/// this ratio it stops before any level could show structure along that axis.
const AXIS_RATIO_MAX: f64 = 1e3;

/// Widest design whose λ can be selected: the one whose spectrum fits its memory budget.
/// Building the spectrum took 46 s at 6,795 columns on four cores and is cubic in the
/// width.
const CERTIFIED_SPECTRUM_MAX: usize =
    (CERTIFIED_SPECTRUM_BYTES / CERTIFIED_SPECTRUM_BYTES_PER_COLUMN_SQUARED).isqrt();
const CERTIFIED_SPECTRUM_BYTES: usize = 512 * 1024 * 1024;
/// The packed upper triangle of the Schur complement takes 4 bytes per squared column and
/// is reduced in place; the fifth is headroom.
/// `zz_measure_certified_spectrum_peak_memory_2546` measures it.
const CERTIFIED_SPECTRUM_BYTES_PER_COLUMN_SQUARED: usize = 5;

/// Most entries of an exact Cholesky factor, 16 bytes each: the full triangle of the
/// widest design λ can be selected for, so that each of those has a factor.
const FACTOR_MAX_NNZ: usize = CERTIFIED_SPECTRUM_MAX * (CERTIFIED_SPECTRUM_MAX + 1) / 2;

/// Hash grid over a point set: cell → indices. The `3^d` cells around a point hold every
/// stored point within one cell width of it.
struct HashGrid {
    width: f64,
    dim: usize,
    cells: HashMap<[i32; 3], Vec<u32>>,
}

impl HashGrid {
    fn new(width: f64, dim: usize) -> Self {
        HashGrid {
            width,
            dim,
            cells: HashMap::new(),
        }
    }

    /// Integer cell of a point; scaled coordinates start at zero, so indices are small.
    fn cell(&self, z: &[f64; 3]) -> [i32; 3] {
        std::array::from_fn(|axis| {
            if axis < self.dim {
                (z[axis] / self.width).floor() as i32
            } else {
                0
            }
        })
    }

    fn insert(&mut self, index: u32, z: &[f64; 3]) {
        self.cells.entry(self.cell(z)).or_default().push(index);
    }

    /// Visit the indices in the cells around `z`, cell by cell in lexicographic order.
    fn for_neighbors(&self, z: &[f64; 3], mut visit: impl FnMut(u32)) {
        let [c0, c1, c2] = self.cell(z);
        let reach = |axis: usize| i32::from(axis < self.dim);
        for i0 in c0 - 1..=c0 + 1 {
            for i1 in c1 - reach(1)..=c1 + reach(1) {
                for i2 in c2 - reach(2)..=c2 + reach(2) {
                    for &index in self.cells.get(&[i0, i1, i2]).into_iter().flatten() {
                        visit(index);
                    }
                }
            }
        }
    }
}

fn distance_squared(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let mut sum = 0.0;
    for axis in 0..3 {
        sum += (a[axis] - b[axis]) * (a[axis] - b[axis]);
    }
    sum
}

/// Wendland-(3,1) bump `(1−r)₊⁴(4r+1)`: positive definite on ℝ^d for d ≤ 3, C², native
/// space H^{(d+3)/2}.
fn wendland(r: f64) -> f64 {
    if r >= 1.0 {
        return 0.0;
    }
    let v = (1.0 - r) * (1.0 - r);
    v * v * (4.0 * r + 1.0)
}

/// Prior precision at radius `h = h₀·2⁻ᵉ`: `(h₀/h)^(2s−d) = 4^{e(s−d/2)}`.
fn level_weight(exponent: f64, sobolev_s: f64, dim: usize) -> f64 {
    4.0_f64.powf(exponent * (sobolev_s - dim as f64 / 2.0))
}

fn strength(log_lambda: f64) -> Result<f64, String> {
    gam_problem::checked_exp_log_strength(log_lambda)
        .map_err(|error| format!("residual cascade: {error}"))
}

/// One resolution level: the centers it adds to the net and their bumps.
struct Level {
    /// Support radius of the bumps.
    delta: f64,
    centers: Vec<[f64; 3]>,
    /// Column of the first center's coefficient.
    first_column: usize,
    grid: HashGrid,
}

impl Level {
    fn new(centers: Vec<[f64; 3]>, delta: f64, first_column: usize, dim: usize) -> Self {
        let mut grid = HashGrid::new(delta, dim);
        for (j, center) in centers.iter().enumerate() {
            grid.insert(j as u32, center);
        }
        Level {
            delta,
            centers,
            first_column,
            grid,
        }
    }

    /// Append the (column, value) pairs of the bumps over `z`, sorted by column.
    fn push_row(&self, z: &[f64; 3], row: &mut Vec<(usize, f64)>) {
        let start = row.len();
        self.grid.for_neighbors(z, |j| {
            let distance = distance_squared(z, &self.centers[j as usize]).sqrt();
            let value = wendland(distance / self.delta);
            if value > 0.0 {
                row.push((self.first_column + j as usize, value));
            }
        });
        row[start..].sort_unstable_by_key(|&(column, _)| column);
    }
}

/// The basis: what a prediction needs besides the coefficients and their covariance.
#[derive(Clone)]
struct Geometry {
    dim: usize,
    /// Axes past `dim` have unit metric and range and a zero corner.
    metric: [f64; 3],
    /// Lower corner and ranges of the scaled bounding box.
    z_lo: [f64; 3],
    z_range: [f64; 3],
    levels: Vec<Arc<Level>>,
}

impl Geometry {
    /// Number of unpenalized (polynomial) columns.
    fn nullity(&self) -> usize {
        self.dim + 1
    }

    fn centers(&self) -> impl Iterator<Item = &[f64; 3]> {
        self.levels.iter().flat_map(|level| &level.centers)
    }

    fn num_centers(&self) -> usize {
        self.levels.iter().map(|level| level.centers.len()).sum()
    }

    /// A raw point in scaled coordinates relative to the box corner.
    fn scaled(&self, x: &[f64]) -> Result<[f64; 3], String> {
        if x.len() != self.dim || x.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "residual cascade: point must be {} finite coordinates, got {x:?}",
                self.dim
            ));
        }
        let mut z = [0.0; 3];
        for axis in 0..self.dim {
            z[axis] = self.metric[axis] * x[axis] - self.z_lo[axis];
        }
        Ok(z)
    }

    /// Basis row at a scaled point as (column, value) pairs sorted by column.
    fn basis_row(&self, z: &[f64; 3]) -> Vec<(usize, f64)> {
        let mut row = vec![(0, 1.0)];
        for axis in 0..self.dim {
            row.push((axis + 1, 2.0 * z[axis] / self.z_range[axis] - 1.0));
        }
        for level in &self.levels {
            level.push_row(z, &mut row);
        }
        row
    }
}

/// The training rows. Those at equal coordinates are merged into one site.
struct Observations {
    /// Number of rows.
    rows: usize,
    /// Scaled coordinates, weighted mean response and total weight of each site.
    z: Vec<[f64; 3]>,
    y: Vec<f64>,
    w: Vec<f64>,
    /// Weighted sum of squares of the rows around the mean of their site: the residual that
    /// no function lowers.
    scatter: f64,
}

impl Observations {
    /// Merge the rows at equal coordinates.
    ///
    /// The normal equations stay the same. A running sum over the rows themselves drifts:
    /// with 700,000 rows at 30 sites by 100 times the rounding of the spectrum, which then
    /// has negative eigenvalues.
    fn new(geometry: &Geometry, xs: &[&[f64]], y: &[f64], w: &[f64]) -> Self {
        let mut data = Observations {
            rows: y.len(),
            z: Vec::new(),
            y: Vec::new(),
            w: Vec::new(),
            scatter: 0.0,
        };
        let mut sites = HashMap::new();
        for (i, (&response, &weight)) in y.iter().zip(w).enumerate() {
            let mut z = [0.0; 3];
            for (axis, x) in xs.iter().enumerate() {
                // Adding zero makes a negative zero positive: they are one site.
                z[axis] = geometry.metric[axis] * x[i] - geometry.z_lo[axis] + 0.0;
            }
            let next = data.z.len();
            let site = *sites.entry(z.map(f64::to_bits)).or_insert(next);
            if site == next {
                data.z.push(z);
                data.y.push(response);
                data.w.push(0.0);
            }
            // Mean and scatter follow the deviation from the mean so far, so neither rounds
            // at the scale of the squared response.
            let deviation = response - data.y[site];
            data.w[site] += weight;
            data.y[site] += deviation * weight / data.w[site];
            data.scatter += weight * deviation * (response - data.y[site]);
        }
        data
    }
}

/// A cascade design: nested nets, sparse design rows and the diagonal multilevel prior.
pub struct ResidualCascadeDesign {
    geometry: Arc<Geometry>,
    data: Arc<Observations>,
    sobolev_s: f64,
    /// Covering radius of the root level.
    h0: f64,
    /// Number of columns.
    m: usize,
    /// Design rows in CSR, sorted by column within a row.
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    vals: Vec<f64>,
    /// Cholesky factor and log-determinant of the polynomial block of `X'WX`.
    null_chol: Vec<f64>,
    null_logdet: f64,
    /// Coefficients of the least-squares fit of the polynomial layer alone.
    trend: Vec<f64>,
    /// `X'W(y − trend)`.
    rhs: Vec<f64>,
    /// Prior precision per column at λ = 1, zero on the polynomial layer.
    pen_diag: Vec<f64>,
    /// `Σ_j log d_j` over the penalized columns.
    pen_logdet: f64,
}

/// The comparison one candidate level was decided on: the change of the restricted
/// likelihood when all its centers are appended at the same λ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefinementCertificate {
    /// Decrease of the penalized residual.
    pub gain: f64,
    /// `log det(I + X₂'W(I − H)X₂/(λd)) ≥ 0`: what the candidates' dimension costs,
    /// weighted by how far the data identify each direction. A bump over no row costs and
    /// gains nothing.
    pub occam: f64,
    /// The gain at which the likelihood breaks even, `rss·(1 − e^{−occam/dof})`.
    pub tolerance: f64,
    /// Change of the restricted log-likelihood; positive exactly when `gain > tolerance`.
    pub evidence: f64,
}

impl RefinementCertificate {
    /// The certificate of a level without centers.
    const EXHAUSTED: Self = Self {
        gain: 0.0,
        occam: 0.0,
        tolerance: 0.0,
        evidence: 0.0,
    };

    fn warrants_refinement(&self) -> bool {
        self.evidence > 0.0
    }
}

impl std::fmt::Display for RefinementCertificate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "gain {:.6e} against break-even {:.6e} (occam {:.6e}), restricted log-likelihood \
             {:+.6e}",
            self.gain, self.tolerance, self.occam, self.evidence
        )
    }
}

/// A capacity that stopped the cascade from adding the next level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefinementObstruction {
    LevelCapacity {
        levels: usize,
        maximum_levels: usize,
    },
    CenterCapacity {
        centers: usize,
        maximum_centers: usize,
    },
    /// The design already has as many penalized columns as the sites identify, and no
    /// scatter around the site means. With more, the REML score does not rise for small λ.
    IdentifiabilityCapacity {
        candidate_columns: usize,
        candidate_penalized_modes: usize,
        identifiable_directions: usize,
    },
    /// The design already has as many columns as λ can be selected for.
    CertifiedSpectrumCapacity {
        candidate_columns: usize,
        certified_spectrum_max: usize,
    },
}

impl std::fmt::Display for RefinementObstruction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::LevelCapacity {
                levels,
                maximum_levels,
            } => write!(
                f,
                "level capacity reached ({levels} of {maximum_levels} levels)"
            ),
            Self::CenterCapacity {
                centers,
                maximum_centers,
            } => write!(
                f,
                "center capacity exceeded ({centers} centers for capacity {maximum_centers})"
            ),
            Self::IdentifiabilityCapacity {
                candidate_columns,
                candidate_penalized_modes,
                identifiable_directions,
            } => write!(
                f,
                "next-level identifiability exhausted ({candidate_penalized_modes} penalized \
                 modes from {candidate_columns} columns against {identifiable_directions} \
                 identifiable directions)"
            ),
            Self::CertifiedSpectrumCapacity {
                candidate_columns,
                certified_spectrum_max,
            } => write!(
                f,
                "next-level certified-spectrum capacity exceeded ({candidate_columns} columns \
                 for capacity {certified_spectrum_max})"
            ),
        }
    }
}

/// Typed failure of a cascade fit.
#[derive(Debug)]
pub enum ResidualCascadeError {
    /// Invalid input or a numerical failure.
    Computation(String),
    /// The design is too wide for the spectrum the λ search is certified on.
    RemlScoreProofUnavailable {
        columns: usize,
        certified_spectrum_max: usize,
    },
    /// The score is flat at its own rounding around the maximum.
    RemlOptimumResolutionFlat {
        lo: f64,
        hi: f64,
        max_score_gap: f64,
        score_resolution: f64,
    },
    /// The certified search spent its subdivision budget without selecting a λ. Carries
    /// the penalized columns and the directions the sample identifies, because a score is
    /// flat over stretches of λ where the former exceed the latter (#2546).
    RemlScoreSearchUndecomposable {
        columns: usize,
        rank: usize,
        identifiable: usize,
        subdivisions: usize,
        budget: usize,
        log_lambda_lo: f64,
        log_lambda_hi: f64,
    },
    /// Two candidates for the maximum are closer than their rounding.
    RemlValueOrderingUnresolved {
        maximum_excess: f64,
        comparison_resolution: f64,
    },
    /// A capacity was reached while one more level still raised the likelihood.
    Underresolved {
        levels: usize,
        centers: usize,
        /// The comparison that warrants the level; `None` when a capacity kept the
        /// candidate design from being formed or factorized.
        evidence: Option<RefinementCertificate>,
        obstruction: RefinementObstruction,
    },
}

impl From<String> for ResidualCascadeError {
    fn from(reason: String) -> Self {
        Self::Computation(reason)
    }
}

impl std::fmt::Display for ResidualCascadeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Computation(reason) => f.write_str(reason),
            Self::RemlScoreProofUnavailable {
                columns,
                certified_spectrum_max,
            } => write!(
                f,
                "residual cascade: automatic REML proof unavailable because the certified \
                 Schur eigendecomposition does not fit its memory budget ({columns} columns \
                 exceed {certified_spectrum_max}); fix log lambda explicitly"
            ),
            Self::RemlOptimumResolutionFlat {
                lo,
                hi,
                max_score_gap,
                score_resolution,
            } => write!(
                f,
                "residual cascade: REML optimum is value-resolved but not stationary on \
                 [{lo}, {hi}] (maximum score gap {max_score_gap}, score resolution \
                 {score_resolution})"
            ),
            Self::RemlScoreSearchUndecomposable {
                columns,
                rank,
                identifiable,
                subdivisions,
                budget,
                log_lambda_lo,
                log_lambda_hi,
            } => write!(
                f,
                "residual cascade: the certified REML score search spent {subdivisions} cell \
                 subdivisions on log lambda in [{log_lambda_lo}, {log_lambda_hi}] without \
                 decomposing it, exceeding the budget {budget}; the design has {rank} \
                 penalized modes ({columns} columns) against {identifiable} identifiable \
                 directions"
            ),
            Self::RemlValueOrderingUnresolved {
                maximum_excess,
                comparison_resolution,
            } => write!(
                f,
                "residual cascade: selected REML representative can trail another exact \
                 candidate by {maximum_excess}, beyond comparison resolution \
                 {comparison_resolution}"
            ),
            Self::Underresolved {
                levels,
                centers,
                evidence,
                obstruction,
            } => {
                write!(
                    f,
                    "residual cascade underresolved after {levels} levels and {centers} centers: "
                )?;
                match evidence {
                    Some(evidence) => {
                        write!(f, "one more level still earns marginal likelihood ({evidence})")?;
                    }
                    None => f.write_str("the design with one more level could not be compared")?,
                }
                write!(f, "; {obstruction}")
            }
        }
    }
}

impl std::error::Error for ResidualCascadeError {}

/// The profiled REML score of a design as a function of λ alone: the positive
/// eigenvalues `θ_i` of the whitened Schur complement and the response's squared
/// coordinates `p_i²` in its eigenbasis.
struct CascadeRemlProfile {
    eigenvalue: Vec<f64>,
    /// Penalty scale of each mode: 1 after whitening. [`AffineRemlProfile`] reads the
    /// pencil `θ_i + λ·1` as two slices.
    penalty: Vec<f64>,
    projected_square: Vec<f64>,
    /// Residual of the polynomial layer alone, the limit for large λ.
    anchor_energy: [f64; 1],
    null_logdet: f64,
    dof: f64,
}

impl CascadeRemlProfile {
    /// The interval of log λ that holds every transition `λ ~ θ_i`: outside it each mode
    /// is within `√ε` of its limit for small or large λ.
    fn log_lambda_domain(&self) -> Result<(f64, f64), String> {
        let smallest = self.eigenvalue.iter().copied().fold(f64::INFINITY, f64::min);
        let largest = self.eigenvalue.iter().copied().fold(0.0, f64::max);
        if !(smallest.is_finite() && largest.is_finite()) {
            return Err(
                "residual cascade: the data identify no positive penalized Schur mode; log lambda \
                 is not estimable"
                    .into(),
            );
        }
        let ln = |value: f64| {
            certified_ln_positive(value).ok_or_else(|| {
                format!("residual cascade: could not enclose the logarithm of {value}")
            })
        };
        let resolution = ln(f64::EPSILON.sqrt())?;
        let lo = ln(smallest)?.add(resolution).lo.max(ln(f64::MIN_POSITIVE)?.lo);
        let hi = ln(largest)?.sub(resolution).hi.min(ln(f64::MAX)?.lo);
        if !(lo.is_finite() && hi.is_finite() && lo < hi) {
            return Err(format!(
                "residual cascade: invalid spectrum-derived log-lambda domain [{lo}, {hi}]"
            ));
        }
        Ok((lo, hi))
    }

    fn score(&self) -> Result<AffineRemlProfile<'_>, String> {
        AffineRemlProfile::new(
            &self.eigenvalue,
            &self.penalty,
            &self.projected_square,
            &self.anchor_energy,
            self.dof,
            self.eigenvalue.len(),
            self.null_logdet,
        )
        .map_err(|error| format!("residual cascade: affine spectral profile rejected: {error}"))
    }
}

impl ResidualCascadeDesign {
    /// Build a design with `levels` complete levels.
    ///
    /// `xs` holds one slice per axis (2 or 3), `metric` the positive scale per axis, and
    /// `sobolev_s` the order of the equivalent seminorm, `d/2 < s ≤ (d+3)/2`.
    pub fn build(
        xs: &[&[f64]],
        y: &[f64],
        w: &[f64],
        metric: &[f64],
        sobolev_s: f64,
        levels: usize,
    ) -> Result<Self, String> {
        if levels == 0 || levels > MAX_LEVELS {
            return Err(format!(
                "residual cascade: levels must be in 1..={MAX_LEVELS}, got {levels}"
            ));
        }
        let mut design = Self::polynomial_layer(xs, y, w, metric, sobolev_s)?;
        for level in 0..levels {
            let exponent = level as f64;
            let centers = design.new_centers(exponent);
            if design.num_centers() + centers.len() > MAX_CENTERS {
                return Err(format!(
                    "residual cascade: center cap {MAX_CENTERS} exceeded at level {level}"
                ));
            }
            design = design.with_level(exponent, centers);
        }
        Ok(design)
    }

    /// The design without a level, from checked input.
    fn polynomial_layer(
        xs: &[&[f64]],
        y: &[f64],
        w: &[f64],
        metric: &[f64],
        sobolev_s: f64,
    ) -> Result<Self, String> {
        let dim = xs.len();
        if !(dim == 2 || dim == 3) {
            return Err(format!(
                "residual cascade: built for scattered 2-3D smooths, got {dim} axes"
            ));
        }
        let n = y.len();
        if w.len() != n || xs.iter().any(|x| x.len() != n) {
            return Err(format!(
                "residual cascade: length mismatch (y={n}, w={}, axes={:?})",
                w.len(),
                xs.iter().map(|x| x.len()).collect::<Vec<_>>()
            ));
        }
        if metric.len() != dim || metric.iter().any(|&s| !(s.is_finite() && s > 0.0)) {
            return Err(format!(
                "residual cascade: metric must be {dim} finite positive scales, got {metric:?}"
            ));
        }
        let half_dim = dim as f64 / 2.0;
        if !(sobolev_s > half_dim && sobolev_s <= half_dim + 1.5) {
            return Err(format!(
                "residual cascade: sobolev_s must lie in (d/2, (d+3)/2] = ({half_dim}, {}] for \
                 the Wendland-(3,1) bump, got {sobolev_s}",
                half_dim + 1.5
            ));
        }
        for i in 0..n {
            if !(y[i].is_finite() && w[i].is_finite() && w[i] > 0.0)
                || xs.iter().any(|x| !x[i].is_finite())
            {
                return Err(format!(
                    "residual cascade: non-finite or non-positive input at row {i}"
                ));
            }
        }
        let mut geometry = Geometry {
            dim,
            metric: [1.0; 3],
            z_lo: [0.0; 3],
            z_range: [1.0; 3],
            levels: Vec::new(),
        };
        for axis in 0..dim {
            let scaled = xs[axis].iter().map(|&x| metric[axis] * x);
            let (lo, hi) = scaled.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), z| {
                (lo.min(z), hi.max(z))
            });
            if !(hi > lo) {
                return Err(format!(
                    "residual cascade: degenerate axis {axis} bounding box [{lo}, {hi}]"
                ));
            }
            geometry.metric[axis] = metric[axis];
            geometry.z_lo[axis] = lo;
            geometry.z_range[axis] = hi - lo;
        }
        let m = geometry.nullity();
        let data = Observations::new(&geometry, xs, y, w);
        if data.z.len() <= m {
            return Err(format!(
                "residual cascade: needs rows at more than {m} different points, got {}",
                data.z.len()
            ));
        }
        let mut gram = vec![0.0; m * m];
        let (mut row_ptr, mut col_idx, mut vals) = (vec![0], Vec::new(), Vec::new());
        for (z, weight) in data.z.iter().zip(&data.w) {
            let row = geometry.basis_row(z);
            for &(a, left) in &row {
                for &(b, right) in &row {
                    gram[a * m + b] += weight * left * right;
                }
                col_idx.push(a as u32);
                vals.push(left);
            }
            row_ptr.push(col_idx.len());
        }
        let null_logdet = cholesky_logdet(&mut gram, m).map_err(|error| {
            format!("residual cascade: polynomial null-space factorization failed: {error}")
        })?;
        let widest = geometry.z_range[..dim].iter().copied().fold(0.0, f64::max);
        let mut design = ResidualCascadeDesign {
            geometry: Arc::new(geometry),
            data: Arc::new(data),
            sobolev_s,
            h0: H0_FRACTION * widest,
            m,
            row_ptr,
            col_idx,
            vals,
            null_chol: gram,
            null_logdet,
            trend: vec![0.0; m],
            rhs: Vec::new(),
            pen_diag: vec![0.0; m],
            pen_logdet: 0.0,
        };
        // The second solve removes the rounding of the first, which grows with the distance
        // of the response from zero.
        for _ in 0..2 {
            let moments = design.moments(&design.residuals(&design.trend));
            let correction = chol_solve(&design.null_chol, m, &moments);
            for (coefficient, correction) in design.trend.iter_mut().zip(correction) {
                *coefficient += correction;
            }
        }
        design.rhs = design.moments(&design.residuals(&design.trend));
        Ok(design)
    }

    /// The centers a level at covering radius `h = h₀·2^{−exponent}` adds to the net: each
    /// data point farther than `h` from the net, then each cell of the `h`-grid over the
    /// bounding box whose midpoint is. Stops one past [`MAX_CENTERS`].
    ///
    /// Covering the box and not only the data is what the norm equivalence needs, and what
    /// lets the variance grow into a gap.
    fn new_centers(&self, exponent: f64) -> Vec<[f64; 3]> {
        let geometry = &*self.geometry;
        let h = self.h0 * 0.5_f64.powf(exponent);
        let mut net: Vec<[f64; 3]> = geometry.centers().copied().collect();
        let known = net.len();
        let mut grid = HashGrid::new(h, geometry.dim);
        for (j, center) in net.iter().enumerate() {
            grid.insert(j as u32, center);
        }
        // Whether the net may still grow after `point` has been offered to it.
        let mut offer = |point: [f64; 3]| {
            let mut covered = false;
            grid.for_neighbors(&point, |j| {
                covered = covered || distance_squared(&point, &net[j as usize]) <= h * h;
            });
            if !covered {
                grid.insert(net.len() as u32, &point);
                net.push(point);
            }
            net.len() <= MAX_CENTERS
        };
        if self.data.z.iter().all(|&point| offer(point)) {
            let cells = |axis: usize| {
                if axis < geometry.dim {
                    (geometry.z_range[axis] / h).ceil() as i64 + 1
                } else {
                    1
                }
            };
            let midpoint = |cell: i64, axis: usize| {
                if axis < geometry.dim {
                    (cell as f64 + 0.5) * h
                } else {
                    0.0
                }
            };
            'fill: for i0 in 0..cells(0) {
                for i1 in 0..cells(1) {
                    for i2 in 0..cells(2) {
                        if !offer([midpoint(i0, 0), midpoint(i1, 1), midpoint(i2, 2)]) {
                            break 'fill;
                        }
                    }
                }
            }
        }
        net.split_off(known)
    }

    /// This design with one more level: bumps on `centers` at radius `h₀·2^{−exponent}`.
    fn with_level(&self, exponent: f64, centers: Vec<[f64; 3]>) -> Self {
        let dim = self.geometry.dim;
        let delta = OVERLAP * self.h0 * 0.5_f64.powf(exponent);
        let weight = level_weight(exponent, self.sobolev_s, dim);
        let m = self.m + centers.len();
        let mut pen_diag = self.pen_diag.clone();
        pen_diag.resize(m, weight);
        let pen_logdet = self.pen_logdet + centers.len() as f64 * weight.ln();
        let level = Level::new(centers, delta, self.m, dim);
        let mut row_ptr = Vec::with_capacity(self.row_ptr.len());
        row_ptr.push(0);
        let (mut col_idx, mut vals) = (Vec::new(), Vec::new());
        let mut added = Vec::new();
        for (i, z) in self.data.z.iter().enumerate() {
            let (columns, values) = self.row(i);
            col_idx.extend_from_slice(columns);
            vals.extend_from_slice(values);
            added.clear();
            level.push_row(z, &mut added);
            for &(column, value) in &added {
                col_idx.push(column as u32);
                vals.push(value);
            }
            row_ptr.push(col_idx.len());
        }
        let mut geometry = (*self.geometry).clone();
        geometry.levels.push(Arc::new(level));
        let mut design = ResidualCascadeDesign {
            geometry: Arc::new(geometry),
            data: Arc::clone(&self.data),
            sobolev_s: self.sobolev_s,
            h0: self.h0,
            m,
            row_ptr,
            col_idx,
            vals,
            null_chol: self.null_chol.clone(),
            null_logdet: self.null_logdet,
            trend: self.trend.clone(),
            rhs: Vec::new(),
            pen_diag,
            pen_logdet,
        };
        design.rhs = design.moments(&design.residuals(&design.trend));
        design
    }

    /// Columns and values of the design row of site `i`.
    fn row(&self, i: usize) -> (&[u32], &[f64]) {
        let span = self.row_ptr[i]..self.row_ptr[i + 1];
        (&self.col_idx[span.clone()], &self.vals[span])
    }

    /// Number of resolution levels.
    pub fn num_levels(&self) -> usize {
        self.geometry.levels.len()
    }

    /// Total centers across all levels.
    pub fn num_centers(&self) -> usize {
        self.m - self.geometry.nullity()
    }

    /// Centers of one level in the original coordinates.
    pub fn centers(&self, level: usize) -> Vec<Vec<f64>> {
        let geometry = &self.geometry;
        geometry.levels[level]
            .centers
            .iter()
            .map(|center| {
                (0..geometry.dim)
                    .map(|axis| (center[axis] + geometry.z_lo[axis]) / geometry.metric[axis])
                    .collect()
            })
            .collect()
    }

    /// Basis row at a raw point as (column, value) pairs sorted by column.
    pub fn basis_row(&self, x: &[f64]) -> Result<Vec<(usize, f64)>, String> {
        Ok(self.geometry.basis_row(&self.geometry.scaled(x)?))
    }

    /// Penalty quadratic `c'Dc` of a coefficient vector.
    pub fn penalty_value(&self, coeff: &[f64]) -> Result<f64, String> {
        if coeff.len() != self.m {
            return Err(format!(
                "residual cascade: coefficient length {} != {}",
                coeff.len(),
                self.m
            ));
        }
        Ok(coeff
            .iter()
            .zip(&self.pen_diag)
            .map(|(&c, &d)| d * c * c)
            .sum())
    }

    /// `A = X'WX + λD` as a sorted upper triangle in CSC, or `None` past
    /// [`FACTOR_MAX_NNZ`] entries: the factor holds at least as many.
    ///
    /// Column `j` is accumulated from the rows that touch it, so the memory beyond `A`
    /// itself is one transposed copy of `X`.
    fn precision(&self, lambda: f64) -> Option<SparseColMat<usize, f64>> {
        let m = self.m;
        let mut start = vec![0_usize; m + 1];
        for &column in &self.col_idx {
            start[column as usize + 1] += 1;
        }
        for j in 0..m {
            start[j + 1] += start[j];
        }
        let mut next = start.clone();
        let mut transposed = vec![(0_u32, 0.0_f64); self.vals.len()];
        for i in 0..self.data.y.len() {
            let (columns, values) = self.row(i);
            for (&column, &value) in columns.iter().zip(values) {
                transposed[next[column as usize]] = (i as u32, value);
                next[column as usize] += 1;
            }
        }
        let mut sum = vec![0.0_f64; m];
        let mut seen = vec![false; m];
        let mut touched: Vec<usize> = Vec::new();
        let (mut col_ptr, mut row_idx, mut entries) = (vec![0], Vec::new(), Vec::new());
        for j in 0..m {
            // The diagonal is stored for every column, also for one no row touches.
            touched.push(j);
            seen[j] = true;
            sum[j] = lambda * self.pen_diag[j];
            for &(i, value) in &transposed[start[j]..start[j + 1]] {
                let weighted = self.data.w[i as usize] * value;
                let (columns, values) = self.row(i as usize);
                for (&column, &other) in columns.iter().zip(values) {
                    let k = column as usize;
                    if k > j {
                        break;
                    }
                    if !seen[k] {
                        seen[k] = true;
                        touched.push(k);
                    }
                    sum[k] += weighted * other;
                }
            }
            touched.sort_unstable();
            for k in touched.drain(..) {
                row_idx.push(k);
                entries.push(sum[k]);
                sum[k] = 0.0;
                seen[k] = false;
            }
            if row_idx.len() > FACTOR_MAX_NNZ {
                return None;
            }
            col_ptr.push(row_idx.len());
        }
        let symbolic = SymbolicSparseColMat::new_checked(m, m, col_ptr, None, row_idx);
        Some(SparseColMat::new(symbolic, entries))
    }

    /// Two blocks of `X'WX`: polynomial rows and bump columns, row by row, and the packed
    /// upper triangle over the bumps.
    fn gram_blocks(&self) -> (Vec<f64>, Vec<f64>) {
        let q = self.geometry.nullity();
        let rank = self.m - q;
        let mut cross = vec![0.0_f64; q * rank];
        let mut bumps = vec![0.0_f64; packed_upper_len(rank)];
        for i in 0..self.data.y.len() {
            let (columns, values) = self.row(i);
            for (position, (&column, &value)) in columns.iter().zip(values).enumerate() {
                let a = column as usize;
                let weighted = self.data.w[i] * value;
                if a < q {
                    // The polynomial columns come first in every row.
                    for (&column, &other) in columns[q..].iter().zip(&values[q..]) {
                        cross[a * rank + (column as usize - q)] += weighted * other;
                    }
                } else {
                    let diagonal = packed_upper_row_offset(rank, a - q);
                    for (&column, &other) in columns[position..].iter().zip(&values[position..]) {
                        bumps[diagonal + (column as usize - a)] += weighted * other;
                    }
                }
            }
        }
        (cross, bumps)
    }

    /// The REML score's spectral form. The eigenvectors are never formed: the reduction
    /// carries the projected response along (#2758).
    fn reml_profile(&self) -> Result<CascadeRemlProfile, String> {
        let q = self.geometry.nullity();
        let rank = self.m - q;
        let (cross, mut schur) = self.gram_blocks();
        // `D^{−1/2}X₁'W(y − trend)`, turned into its coordinates in the eigenbasis below.
        let mut projected: Vec<f64> = self.rhs[q..]
            .iter()
            .zip(&self.pen_diag[q..])
            .map(|(&moment, &precision)| moment / precision.sqrt())
            .collect();
        let mut eliminated = vec![0.0_f64; q * rank];
        for j in 0..rank {
            let column: Vec<f64> = (0..q).map(|k| cross[k * rank + j]).collect();
            for (k, value) in chol_solve(&self.null_chol, q, &column).into_iter().enumerate() {
                eliminated[k * rank + j] = value;
            }
        }
        // `B = D^{−1/2}(G₁₁ − G₁₀G₀₀⁻¹G₀₁)D^{−1/2}` in place.
        for i in 0..rank {
            let diagonal = packed_upper_row_offset(rank, i);
            for j in i..rank {
                let mut value = schur[diagonal + (j - i)];
                for k in 0..q {
                    value -= cross[k * rank + i] * eliminated[k * rank + j];
                }
                schur[diagonal + (j - i)] =
                    value / (self.pen_diag[q + i] * self.pen_diag[q + j]).sqrt();
            }
        }
        let eigenvalues = packed_symmetric_spectrum_with_probe(rank, &mut schur, &mut projected)
            .map_err(|error| {
                format!("residual cascade: Schur-complement eigendecomposition failed: {error}")
            })?;
        let scale = eigenvalues.iter().fold(0.0_f64, |scale, value| scale.max(value.abs()));
        // The decomposition rounds once per column, a sum in the Gram matrix once per site.
        let bound = f64::EPSILON * rank.max(self.data.z.len()) as f64 * scale;
        if let Some(value) = eigenvalues
            .iter()
            .find(|&&value| !(value.is_finite() && value >= -bound))
        {
            return Err(format!(
                "residual cascade: penalty-whitened Schur complement is not positive \
                 semidefinite (eigenvalue {value})"
            ));
        }
        // An eigenvalue within the rounding is a direction the data do not identify. It is
        // dropped, which is exact: its response coordinate is zero (`Bv = 0` gives `Zv = 0`
        // for `B = Z'WZ`, so `v'Z'Wy = 0`), and in the determinant `log(0 + λ)` cancels one
        // `log λ` of the penalty's rank. Kept at its rounded value it would set the small end
        // of the λ domain and divide rounding by λ there. The rounding is read off the
        // negative eigenvalues where it exceeds the decomposition's own: the bound over the
        // sites is far too wide for a sum of different terms, and would drop directions that
        // many sites do identify.
        let roundoff = eigenvalues
            .iter()
            .fold(f64::EPSILON * rank as f64 * scale, |roundoff, &value| roundoff.max(-value));
        let (eigenvalue, projected_square): (Vec<f64>, Vec<f64>) = eigenvalues
            .iter()
            .zip(&projected)
            .filter(|&(&value, _)| value > roundoff)
            .map(|(&value, &coordinate)| (value, coordinate * coordinate))
            .unzip();
        Ok(CascadeRemlProfile {
            penalty: vec![1.0; eigenvalue.len()],
            eigenvalue,
            projected_square,
            anchor_energy: [self.misfit(&self.trend)],
            null_logdet: self.null_logdet,
            dof: self.residual_degrees_of_freedom(),
        })
    }

    /// `X'Wr` of a value per site.
    fn moments(&self, r: &[f64]) -> Vec<f64> {
        let mut moments = vec![0.0; self.m];
        for (i, (value, weight)) in r.iter().zip(&self.data.w).enumerate() {
            let (columns, values) = self.row(i);
            for (&column, &entry) in columns.iter().zip(values) {
                moments[column as usize] += weight * value * entry;
            }
        }
        moments
    }

    /// `y − Xc` at every site, over the leading columns `c` covers.
    fn residuals(&self, coeff: &[f64]) -> Vec<f64> {
        (0..self.data.y.len())
            .map(|i| {
                let (columns, values) = self.row(i);
                let fitted: f64 = columns
                    .iter()
                    .zip(values)
                    .take_while(|&(&column, _)| (column as usize) < coeff.len())
                    .map(|(&column, &value)| value * coeff[column as usize])
                    .sum();
                self.data.y[i] - fitted
            })
            .collect()
    }

    /// `‖y − Xc‖²_W` over the training rows, for `c` as in [`Self::residuals`].
    ///
    /// Formed as the sum of squares it is (#2280). `y'Wy − c'X'Wy` equals it only at the
    /// exact solution, takes the solve's error at first order, and rounds at the scale of
    /// `y'Wy`.
    fn misfit(&self, coeff: &[f64]) -> f64 {
        let squares = self.residuals(coeff).into_iter().zip(&self.data.w);
        let between: f64 = squares.map(|(residual, weight)| weight * residual * residual).sum();
        between + self.data.scatter
    }

    /// Penalized residual `‖y − Xc‖²_W + λ·c'Dc`.
    fn rss_pen(&self, lambda: f64, coeff: &[f64]) -> f64 {
        let penalty: f64 = coeff
            .iter()
            .zip(&self.pen_diag)
            .map(|(&c, &d)| lambda * d * c * c)
            .sum();
        self.misfit(coeff) + penalty
    }

    /// Fit at a fixed `log λ` with σ² profiled.
    pub fn fit_at(&self, log_lambda: f64) -> Result<ResidualCascadeFit, String> {
        self.factorized_fit(log_lambda)?.ok_or_else(|| {
            format!(
                "residual cascade: the Cholesky factor of a design with {} columns has more than \
                 {FACTOR_MAX_NNZ} entries",
                self.m
            )
        })
    }

    /// [`Self::fit_at`], or `None` when the Cholesky factor exceeds [`FACTOR_MAX_NNZ`].
    fn factorized_fit(&self, log_lambda: f64) -> Result<Option<ResidualCascadeFit>, String> {
        let lambda = strength(log_lambda)?;
        let Some(precision) = self.precision(lambda) else {
            return Ok(None);
        };
        let failed = |error: gam_linalg::LinalgError| {
            format!(
                "residual cascade: exact factorization of X'WX + {lambda} D with {} columns \
                 failed: {error}",
                self.m
            )
        };
        if self.m > CERTIFIED_SPECTRUM_MAX
            && SparseFactorPlan::new(&precision).map_err(failed)?.factor_nnz() > FACTOR_MAX_NNZ
        {
            return Ok(None);
        }
        let factor = factorize_sparse_spd_strict(&precision).map_err(failed)?;
        let mut coeff = solve_sparse_spd(&factor, &ArrayView1::from(&self.rhs))
            .map_err(failed)?
            .to_vec();
        for (coefficient, trend) in coeff.iter_mut().zip(&self.trend) {
            *coefficient += trend;
        }
        let rss_pen = self.rss_pen(lambda, &coeff);
        if !(rss_pen > 0.0) {
            return Err(format!(
                "residual cascade: degenerate penalized residual {rss_pen}"
            ));
        }
        let dof = self.residual_degrees_of_freedom();
        let sigma2 = rss_pen / dof;
        let penalty_logdet = self.num_centers() as f64 * log_lambda + self.pen_logdet;
        let logdet = logdet_from_factor(&factor).map_err(failed)? - penalty_logdet;
        Ok(Some(ResidualCascadeFit {
            geometry: Arc::clone(&self.geometry),
            training_sample_size: self.data.rows,
            precision,
            factor,
            coeff,
            log_lambda,
            sigma2,
            restricted_loglik: -0.5 * (logdet + dof * sigma2.ln() + dof),
            rss_pen,
            refinement: None,
        }))
    }

    /// Fit with `log λ` at the certified global maximum of the REML score: every
    /// stationary interval of the domain is isolated from enclosures of the derivative,
    /// refined, and compared with both ends.
    pub fn fit_reml(&self) -> Result<ResidualCascadeFit, ResidualCascadeError> {
        if self.m > CERTIFIED_SPECTRUM_MAX {
            return Err(ResidualCascadeError::RemlScoreProofUnavailable {
                columns: self.m,
                certified_spectrum_max: CERTIFIED_SPECTRUM_MAX,
            });
        }
        let profile = self.reml_profile()?;
        let score = profile.score()?;
        let (lo, hi) = profile.log_lambda_domain()?;
        let failed = |error: &dyn std::fmt::Display| {
            format!("residual cascade: REML stationary isolation failed: {error}")
        };
        let search = match score.maximize_value_ordered(lo, hi, f64::EPSILON.sqrt()) {
            Ok(search) => search,
            Err(ScoreSearchError::SubdivisionBudget {
                subdivisions,
                budget,
                ..
            }) => {
                return Err(ResidualCascadeError::RemlScoreSearchUndecomposable {
                    columns: self.m,
                    rank: self.num_centers(),
                    identifiable: self.identifiable_directions(),
                    subdivisions,
                    budget,
                    log_lambda_lo: lo,
                    log_lambda_hi: hi,
                });
            }
            Err(error) => return Err(failed(&error).into()),
        };
        let ordering = &search.value_certificate;
        if ordering.maximum_excess > ordering.comparison_resolution {
            return Err(ResidualCascadeError::RemlValueOrderingUnresolved {
                maximum_excess: ordering.maximum_excess,
                comparison_resolution: ordering.comparison_resolution,
            });
        }
        let bracket = match search.location {
            ScoreOptimumLocation::LowerBoundary => ClosedInterval::point(search.lower_boundary.x),
            ScoreOptimumLocation::UpperBoundary => ClosedInterval::point(search.upper_boundary.x),
            ScoreOptimumLocation::Stationary(index) => search.stationary_points[index].bracket,
            ScoreOptimumLocation::ResolutionFlat(index) => {
                let flat = &search.resolution_flat_regions[index];
                return Err(ResidualCascadeError::RemlOptimumResolutionFlat {
                    lo: flat.bracket.lo,
                    hi: flat.bracket.hi,
                    max_score_gap: flat.max_score_gap,
                    score_resolution: flat.score_resolution,
                });
            }
        };
        let kkt = score
            .enclose(bracket.lo, bracket.hi)
            .map_err(|error| failed(&error))?;
        let kkt_holds = match search.location {
            ScoreOptimumLocation::LowerBoundary => kkt.derivative.hi <= 0.0,
            ScoreOptimumLocation::UpperBoundary => kkt.derivative.lo >= 0.0,
            ScoreOptimumLocation::Stationary(_) | ScoreOptimumLocation::ResolutionFlat(_) => {
                kkt.derivative.contains_zero() && kkt.curvature.hi < 0.0
            }
        };
        if !kkt_holds {
            return Err(ResidualCascadeError::Computation(format!(
                "residual cascade: exact-real REML KKT certificate failed on {bracket:?}: {kkt:?}"
            )));
        }
        Ok(self.fit_at(search.optimum.x)?)
    }

    /// Restricted degrees of freedom of the training rows.
    fn residual_degrees_of_freedom(&self) -> f64 {
        (self.data.rows - self.geometry.nullity()) as f64
    }

    /// Directions of the penalized space the sites can identify.
    fn identifiable_directions(&self) -> usize {
        self.data.z.len() - self.geometry.nullity()
    }

    /// Penalized columns the design may still take before λ is no longer identified or can
    /// no longer be selected; the limit that binds once none are left.
    ///
    /// With a column per site the fit can pass through every site mean. Scatter around the
    /// means then still bounds σ² from below and the score rises for small λ, so the number
    /// of columns is no limit. Without scatter it does not rise there.
    fn room(&self, candidate_columns: usize) -> Result<usize, RefinementObstruction> {
        let nullity = self.geometry.nullity();
        let identifiable_directions = self.identifiable_directions();
        let selectable = CERTIFIED_SPECTRUM_MAX - nullity;
        let sites_limit = self.data.scatter == 0.0 && identifiable_directions <= selectable;
        let limit = if sites_limit { identifiable_directions } else { selectable };
        match limit.saturating_sub(self.num_centers()) {
            0 if sites_limit => {
                Err(RefinementObstruction::IdentifiabilityCapacity {
                    candidate_columns,
                    candidate_penalized_modes: candidate_columns - nullity,
                    identifiable_directions,
                })
            }
            0 => Err(RefinementObstruction::CertifiedSpectrumCapacity {
                candidate_columns,
                certified_spectrum_max: CERTIFIED_SPECTRUM_MAX,
            }),
            room => Ok(room),
        }
    }

    /// Compare `fit`, a fit of this design, with one more level at radius
    /// `h₀·2^{−exponent}`.
    fn next_level(&self, fit: &ResidualCascadeFit, exponent: f64) -> Result<NextLevel, String> {
        let centers = self.new_centers(exponent);
        if centers.is_empty() {
            return Ok(NextLevel::Spent(RefinementCertificate::EXHAUSTED));
        }
        let total = self.num_centers() + centers.len();
        let uncompared = |obstruction| {
            Ok(NextLevel::Refused {
                evidence: None,
                obstruction,
            })
        };
        if total > MAX_CENTERS {
            return uncompared(RefinementObstruction::CenterCapacity {
                centers: total,
                maximum_centers: MAX_CENTERS,
            });
        }
        if exponent >= MAX_LEVELS as f64 {
            return uncompared(RefinementObstruction::LevelCapacity {
                levels: self.num_levels(),
                maximum_levels: MAX_LEVELS,
            });
        }
        let complete = self.with_level(exponent, centers);
        let Some(refined) = complete.factorized_fit(fit.log_lambda)? else {
            return uncompared(RefinementObstruction::CertifiedSpectrumCapacity {
                candidate_columns: complete.m,
                certified_spectrum_max: CERTIFIED_SPECTRUM_MAX,
            });
        };
        let evidence = level_evidence(fit, &refined)?;
        log::trace!(
            "[cascade] {} centers, next level at exponent {exponent}: {evidence}",
            self.num_centers()
        );
        if !evidence.warrants_refinement() {
            return Ok(NextLevel::Spent(evidence));
        }
        Ok(match self.room(complete.m) {
            Ok(room) => NextLevel::Warranted { complete, room },
            Err(obstruction) => NextLevel::Refused {
                evidence: Some(evidence),
                obstruction,
            },
        })
    }

    /// The `count` centers of the finest level whose columns have the largest gradient
    /// `|x_j'Wr|` at the residual `r` of `fit`, a fit without that level (#2700).
    fn steepest_centers(&self, fit: &ResidualCascadeFit, count: usize) -> Vec<[f64; 3]> {
        let level = &self.geometry.levels[self.num_levels() - 1];
        let gradient = &self.moments(&self.residuals(&fit.coeff))[level.first_column..];
        let mut order: Vec<usize> = (0..gradient.len()).collect();
        order.sort_by(|&a, &b| gradient[b].abs().total_cmp(&gradient[a].abs()).then(a.cmp(&b)));
        order.truncate(count);
        order.sort_unstable();
        order.into_iter().map(|j| level.centers[j]).collect()
    }
}

/// What is known about the level after a fitted design.
enum NextLevel {
    /// It does not raise the likelihood, whether or not there is room for it.
    Spent(RefinementCertificate),
    /// It raises the likelihood, and the cascade may take `room` more columns.
    Warranted {
        /// The design with every center of the level.
        complete: ResidualCascadeDesign,
        room: usize,
    },
    /// It raises the likelihood or could not be compared, and a capacity keeps it out.
    Refused {
        evidence: Option<RefinementCertificate>,
        obstruction: RefinementObstruction,
    },
}

/// Fitted cascade.
pub struct ResidualCascadeFit {
    geometry: Arc<Geometry>,
    training_sample_size: usize,
    /// `X'WX + λD` at this fit's λ, upper triangle, and its Cholesky factor.
    precision: SparseColMat<usize, f64>,
    factor: SparseExactFactor,
    /// Coefficients: the polynomial layer, then the levels.
    pub coeff: Vec<f64>,
    /// `log λ = log σ²/τ²`.
    log_lambda: f64,
    /// Profiled observation variance.
    pub sigma2: f64,
    /// Restricted log-likelihood up to constants that depend on neither λ nor the depth of
    /// the cascade.
    pub restricted_loglik: f64,
    /// Penalized residual `‖y − Xc‖²_W + λ·c'Dc`.
    pub rss_pen: f64,
    /// The comparison that ended the refinement, for a fit of [`fit_residual_cascade`]:
    /// among the levels compared, the one closest to being warranted.
    pub refinement: Option<RefinementCertificate>,
}

impl ResidualCascadeFit {
    pub fn log_lambda(&self) -> f64 {
        self.log_lambda
    }

    pub fn lambda(&self) -> f64 {
        self.log_lambda.exp()
    }

    /// Number of training rows.
    pub fn training_sample_size(&self) -> usize {
        self.training_sample_size
    }

    /// Restricted degrees of freedom `n − (dim + 1)`. Every posterior covariance of the
    /// cascade scales with σ² at fixed λ, so under the scale-invariant reference prior the
    /// posterior of `f(x)` is Student-t on these degrees of freedom.
    pub fn residual_degrees_of_freedom(&self) -> f64 {
        (self.training_sample_size - self.geometry.nullity()) as f64
    }

    /// Posterior mean and variance `σ̂²·x'(X'WX+λD)⁻¹x` at a raw point.
    pub fn predict(&self, x: &[f64]) -> Result<(f64, f64), String> {
        let mut row = Array1::<f64>::zeros(self.coeff.len());
        let mut mean = 0.0;
        for (column, value) in self.geometry.basis_row(&self.geometry.scaled(x)?) {
            row[column] = value;
            mean += value * self.coeff[column];
        }
        let solved = solve_sparse_spd(&self.factor, &row).map_err(|error| {
            format!("residual cascade: posterior-variance solve failed: {error}")
        })?;
        Ok((mean, self.sigma2 * row.dot(&solved)))
    }

    /// Number of resolution levels.
    pub fn num_levels(&self) -> usize {
        self.geometry.levels.len()
    }

    /// Number of coefficients.
    pub fn num_coeffs(&self) -> usize {
        self.coeff.len()
    }

    /// Total centers across all levels.
    pub fn num_centers(&self) -> usize {
        self.geometry.num_centers()
    }

    /// Everything `predict` and the reports need, without the training rows.
    pub fn to_state(&self) -> ResidualCascadeState {
        let geometry = &self.geometry;
        let dim = geometry.dim;
        let (symbolic, values) = self.precision.parts();
        ResidualCascadeState {
            training_sample_size: self.training_sample_size,
            metric: geometry.metric[..dim].to_vec(),
            z_lo: geometry.z_lo[..dim].to_vec(),
            z_range: geometry.z_range[..dim].to_vec(),
            levels: geometry
                .levels
                .iter()
                .map(|level| LevelState {
                    delta: level.delta,
                    centers: level
                        .centers
                        .iter()
                        .flat_map(|center| center[..dim].iter().copied())
                        .collect(),
                })
                .collect(),
            coeff: self.coeff.clone(),
            log_lambda: self.log_lambda,
            sigma2: self.sigma2,
            restricted_loglik: self.restricted_loglik,
            rss_pen: self.rss_pen,
            precision_col_ptr: symbolic.col_ptr().to_vec(),
            precision_row_idx: symbolic.row_idx().to_vec(),
            precision_values: values.to_vec(),
        }
    }

    /// Rebuild a fit that predicts as the saved one, up to the rounding of its new Cholesky
    /// factor. A payload that is not such a fit is refused here and not in a later `predict`.
    pub fn from_state(state: &ResidualCascadeState) -> Result<Self, String> {
        let refused = |what: &str| Err(format!("residual cascade state: {what}"));
        let positive = |values: &[f64]| values.iter().all(|&v| v.is_finite() && v > 0.0);
        let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
        let dim = state.metric.len();
        if !(dim == 2 || dim == 3) || state.z_lo.len() != dim || state.z_range.len() != dim {
            return refused("the metric and the box must have the same 2 or 3 axes");
        }
        if !(positive(&state.metric) && positive(&state.z_range) && finite(&state.z_lo)) {
            return refused("the metric and the box ranges must be finite and positive");
        }
        if state.training_sample_size <= dim + 1 {
            return refused("too few training rows for the degrees of freedom");
        }
        let axes = |values: &[f64], fill: f64| {
            std::array::from_fn(|axis| values.get(axis).copied().unwrap_or(fill))
        };
        let mut geometry = Geometry {
            dim,
            metric: axes(&state.metric, 1.0),
            z_lo: axes(&state.z_lo, 0.0),
            z_range: axes(&state.z_range, 1.0),
            levels: Vec::with_capacity(state.levels.len()),
        };
        let mut m = geometry.nullity();
        for level in &state.levels {
            if !(positive(&[level.delta]) && finite(&level.centers))
                || level.centers.len() % dim != 0
            {
                return refused("a level has an invalid radius or center");
            }
            let centers: Vec<[f64; 3]> = level
                .centers
                .chunks_exact(dim)
                .map(|center| axes(center, 0.0))
                .collect();
            let first_column = m;
            m += centers.len();
            let level = Level::new(centers, level.delta, first_column, dim);
            geometry.levels.push(Arc::new(level));
        }
        if state.coeff.len() != m || !finite(&state.coeff) {
            return refused("the coefficients do not match the basis");
        }
        gam_problem::validate_log_strength(state.log_lambda)
            .map_err(|error| format!("residual cascade state: {error}"))?;
        if !(positive(&[state.sigma2]) && finite(&[state.restricted_loglik, state.rss_pen])) {
            return refused("invalid variance, likelihood or residual");
        }
        // Each column of the upper triangle ends with its diagonal entry.
        let (col_ptr, row_idx) = (&state.precision_col_ptr, &state.precision_row_idx);
        let columns_valid = col_ptr.windows(2).enumerate().all(|(column, span)| {
            row_idx.get(span[0]..span[1]).is_some_and(|rows| {
                rows.last() == Some(&column) && rows.windows(2).all(|pair| pair[0] < pair[1])
            })
        });
        if col_ptr.len() != m + 1
            || col_ptr[0] != 0
            || col_ptr[m] != row_idx.len()
            || state.precision_values.len() != row_idx.len()
            || !columns_valid
        {
            return refused("the precision matrix is not an upper triangle over the coefficients");
        }
        let symbolic =
            SymbolicSparseColMat::new_checked(m, m, col_ptr.clone(), None, row_idx.clone());
        let precision = SparseColMat::new(symbolic, state.precision_values.clone());
        let factor = factorize_sparse_spd_strict(&precision)
            .map_err(|error| format!("residual cascade state: precision matrix: {error}"))?;
        Ok(ResidualCascadeFit {
            geometry: Arc::new(geometry),
            training_sample_size: state.training_sample_size,
            precision,
            factor,
            coeff: state.coeff.clone(),
            log_lambda: state.log_lambda,
            sigma2: state.sigma2,
            restricted_loglik: state.restricted_loglik,
            rss_pen: state.rss_pen,
            refinement: None,
        })
    }
}

/// One level of a saved cascade.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LevelState {
    pub delta: f64,
    /// Scaled coordinates, center by center.
    pub centers: Vec<f64>,
}

/// A saved [`ResidualCascadeFit`]: the basis, the coefficients and the sparse posterior
/// precision `X'WX + λD` (upper triangle in CSC), which loading factorizes again.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ResidualCascadeState {
    pub training_sample_size: usize,
    /// One scale per axis.
    pub metric: Vec<f64>,
    pub z_lo: Vec<f64>,
    pub z_range: Vec<f64>,
    pub levels: Vec<LevelState>,
    pub coeff: Vec<f64>,
    pub log_lambda: f64,
    pub sigma2: f64,
    pub restricted_loglik: f64,
    pub rss_pen: f64,
    pub precision_col_ptr: Vec<usize>,
    pub precision_row_idx: Vec<usize>,
    pub precision_values: Vec<f64>,
}

/// Compare a fit with a fit at the same λ of a design that adds columns to it.
///
/// Both profile σ², so the Occam term is what the two likelihoods leave after the residual
/// term: `2·evidence = dof·log(rss/rss_refined) − occam`.
fn level_evidence(
    fit: &ResidualCascadeFit,
    refined: &ResidualCascadeFit,
) -> Result<RefinementCertificate, String> {
    let dof = fit.residual_degrees_of_freedom();
    // Neither the decrease of a minimum over a larger space nor the log-determinant of
    // `I + PSD` is negative; rounding can make them so.
    let gain = (fit.rss_pen - refined.rss_pen).max(0.0);
    let evidence = refined.restricted_loglik - fit.restricted_loglik;
    let occam = (dof * (fit.rss_pen / refined.rss_pen).ln() - 2.0 * evidence).max(0.0);
    if !(gain.is_finite() && occam.is_finite() && evidence.is_finite()) {
        return Err(format!(
            "residual cascade: the comparison with the next level is not finite \
             (gain {gain}, occam {occam}, evidence {evidence})"
        ));
    }
    Ok(RefinementCertificate {
        gain,
        occam,
        tolerance: -fit.rss_pen * (-occam / dof).exp_m1(),
        evidence,
    })
}

/// Fit the cascade: start at [`INITIAL_LEVELS`], select λ, and add levels until one more no
/// longer raises the restricted likelihood.
pub fn fit_residual_cascade(
    xs: &[&[f64]],
    y: &[f64],
    w: &[f64],
    metric: &[f64],
    sobolev_s: f64,
) -> Result<ResidualCascadeFit, ResidualCascadeError> {
    let mut design = ResidualCascadeDesign::build(xs, y, w, metric, sobolev_s, INITIAL_LEVELS)?;
    let ranges = &design.geometry.z_range[..xs.len()];
    let narrowest = ranges.iter().copied().fold(f64::INFINITY, f64::min);
    let ratio = ranges.iter().copied().fold(0.0, f64::max) / narrowest;
    if ratio > AXIS_RATIO_MAX {
        return Err(ResidualCascadeError::Computation(format!(
            "residual cascade: the scaled axis ranges differ by a factor of {ratio:.3e}, more \
             than {AXIS_RATIO_MAX:.0e}; rescale the coordinates"
        )));
    }
    // Whether the finest level left candidates behind. They are compared as well before a
    // fit is returned.
    let mut partial = false;
    loop {
        let mut fit = design.fit_reml()?;
        let next = design.num_levels() as f64;
        let pending = if partial { vec![next - 1.0, next] } else { vec![next] };
        let mut refined = None;
        for exponent in pending {
            match design.next_level(&fit, exponent)? {
                NextLevel::Spent(spent) => {
                    // The level closest to being warranted has the largest evidence. Gains
                    // of levels of different width do not compare.
                    if fit.refinement.is_none_or(|best| spent.evidence > best.evidence) {
                        fit.refinement = Some(spent);
                    }
                }
                NextLevel::Warranted { complete, room } => {
                    refined = Some((complete, room));
                    break;
                }
                NextLevel::Refused {
                    evidence,
                    obstruction,
                } => {
                    return Err(ResidualCascadeError::Underresolved {
                        levels: design.num_levels(),
                        centers: design.num_centers(),
                        evidence,
                        obstruction,
                    });
                }
            }
        }
        let Some((complete, room)) = refined else {
            return Ok(fit);
        };
        partial = complete.num_centers() - design.num_centers() > room;
        design = if partial {
            design.with_level(next, complete.steepest_centers(&fit, room))
        } else {
            complete
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);

    impl TestRng {
        fn uniform(&mut self) -> f64 {
            (gam_linalg::utils::splitmix64(&mut self.0) >> 11) as f64 / (1_u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            let u1 = (self.uniform() + f64::EPSILON).min(1.0 - f64::EPSILON);
            let u2 = self.uniform();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    /// Coordinates, response and weights of a 2-D sample.
    struct Sample {
        x1: Vec<f64>,
        x2: Vec<f64>,
        y: Vec<f64>,
        w: Vec<f64>,
    }

    impl Sample {
        /// A `side × side` lattice with a smooth response plus a deterministic wobble.
        fn lattice(side: usize) -> Self {
            let mut sample = Self::empty();
            for i in 0..side {
                for j in 0..side {
                    let a = i as f64 / (side - 1) as f64;
                    let b = j as f64 / (side - 1) as f64;
                    let wobble = 0.07 * ((3 * i + 5 * j) % 7) as f64;
                    sample.push(a, b, (2.3 * a).sin() + (1.7 * b).cos() + wobble, 1.0);
                }
            }
            sample
        }

        /// Uniform points with `truth` plus normal noise; every seventh row has half weight
        /// when `weighted`.
        fn scattered(
            n: usize,
            seed: u64,
            noise: f64,
            weighted: bool,
            truth: fn(f64, f64) -> f64,
        ) -> Self {
            let mut rng = TestRng(seed);
            let mut sample = Self::empty();
            for row in 0..n {
                let (a, b) = (rng.uniform(), rng.uniform());
                let weight = if weighted && row % 7 == 0 { 0.5 } else { 1.0 };
                sample.push(a, b, truth(a, b) + noise * rng.normal(), weight);
            }
            sample
        }

        fn empty() -> Self {
            Sample {
                x1: Vec::new(),
                x2: Vec::new(),
                y: Vec::new(),
                w: Vec::new(),
            }
        }

        fn push(&mut self, a: f64, b: f64, y: f64, w: f64) {
            self.x1.push(a);
            self.x2.push(b);
            self.y.push(y);
            self.w.push(w);
        }

        fn design(&self, sobolev_s: f64, levels: usize) -> ResidualCascadeDesign {
            let axes = [self.x1.as_slice(), self.x2.as_slice()];
            ResidualCascadeDesign::build(&axes, &self.y, &self.w, &[1.0, 1.0], sobolev_s, levels)
                .expect("cascade design")
        }

        fn fit(&self, sobolev_s: f64) -> Result<ResidualCascadeFit, ResidualCascadeError> {
            let axes = [self.x1.as_slice(), self.x2.as_slice()];
            fit_residual_cascade(&axes, &self.y, &self.w, &[1.0, 1.0], sobolev_s)
        }

        /// Directions of the penalized space the rows can identify.
        fn identifiable(&self) -> usize {
            self.y.len() - 3
        }
    }

    fn planted_sine(a: f64, b: f64) -> f64 {
        (std::f64::consts::TAU * a).sin() * (std::f64::consts::TAU * b).sin()
    }

    /// The design with every center the net offers at `exponent`.
    fn refined(design: &ResidualCascadeDesign, exponent: f64) -> ResidualCascadeDesign {
        design.with_level(exponent, design.new_centers(exponent))
    }

    /// Rows at equal coordinates count as one site with their weighted mean. The fit is the one
    /// to the means, with the scatter around them in the residual; λ is selected although the
    /// sum over the rows themselves would drift, and only as many directions are identified
    /// as there are sites.
    #[test]
    fn many_rows_at_few_sites_are_fitted_as_their_means() {
        let places = Sample::scattered(30, 0x1032_0114, 0.0, false, planted_sine);
        let mut rng = TestRng(0x1032_0115);
        let mut rows = Sample::empty();
        let mut means = Sample::empty();
        let mut members = vec![Vec::new(); places.y.len()];
        for row in 0..700_000 {
            // The first rows name the sites in order, so that both designs have the same net.
            let site = if row < places.y.len() {
                row
            } else {
                (rng.uniform() * places.y.len() as f64) as usize
            };
            let y = places.y[site] + 0.5 * rng.normal();
            let w = if members[site].len() % 7 == 0 { 0.5 } else { 1.0 };
            rows.push(places.x1[site], places.x2[site], y, w);
            members[site].push((y, w));
        }
        let mut scatter = 0.0;
        for (site, members) in members.iter().enumerate() {
            let weight: f64 = members.iter().map(|&(_, w)| w).sum();
            let mean = members.iter().map(|&(y, w)| w * y).sum::<f64>() / weight;
            scatter += members.iter().map(|&(y, w)| w * (y - mean).powi(2)).sum::<f64>();
            means.push(places.x1[site], places.x2[site], mean, weight);
        }
        let design = rows.design(2.5, 3);
        assert!(design.num_centers() > means.identifiable(), "premise: a wide design");
        let modes = design.reml_profile().expect("profile").eigenvalue.len();
        assert_eq!(modes, means.identifiable());
        let fit = design.fit_reml().expect("REML fit of the rows");
        let reference = means.design(2.5, 3).fit_at(fit.log_lambda).expect("fit of the means");
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + b.abs());
        for (&coefficient, &expected) in fit.coeff.iter().zip(&reference.coeff) {
            assert!(close(coefficient, expected), "{coefficient} against {expected}");
        }
        assert!(close(fit.rss_pen, reference.rss_pen + scatter), "{}", fit.rss_pen);
        assert_eq!(fit.training_sample_size(), rows.y.len());
        assert!(close(fit.sigma2, fit.rss_pen / (rows.y.len() - 3) as f64));
    }

    /// Repeated rows leave λ identified with more columns than sites, so the refinement goes
    /// on until a level is no longer worth it. Without scatter the sites are the limit.
    #[test]
    fn scatter_at_repeated_sites_lets_the_refinement_pass_the_number_of_sites() {
        const SITES: usize = 60;
        let mut rng = TestRng(31);
        let (mut noisy, mut exact) = (Sample::empty(), Sample::empty());
        for row in 0..3_000 {
            let (mut a, mut b) = (rng.uniform(), rng.uniform());
            if row >= SITES {
                (a, b) = (noisy.x1[row % SITES], noisy.x2[row % SITES]);
            }
            let truth = (std::f64::consts::TAU * a).sin() * (std::f64::consts::TAU * b).cos();
            noisy.push(a, b, truth + 0.1 * rng.normal(), if row % 7 == 0 { 0.5 } else { 1.0 });
            exact.push(a, b, truth, 1.0);
        }
        let fit = noisy.fit(2.0).expect("fit of repeated rows");
        assert!(fit.num_centers() > SITES, "{} centers", fit.num_centers());
        assert!(!fit.refinement.expect("comparison").warrants_refinement());

        let narrow = exact.design(2.0, 3);
        assert_eq!(narrow.room(narrow.m), Ok(SITES - 3 - narrow.num_centers()));
        let wide = exact.design(2.0, 4);
        assert_eq!(
            wide.room(wide.m),
            Err(RefinementObstruction::IdentifiabilityCapacity {
                candidate_columns: wide.m,
                candidate_penalized_modes: wide.num_centers(),
                identifiable_directions: SITES - 3,
            })
        );
    }

    /// A linear function added to the response moves the predictions by itself and leaves λ
    /// and σ² as they are, also where it is 10⁸ times larger than the noise.
    #[test]
    fn a_trend_in_the_response_leaves_lambda_and_the_variance() {
        let sample = Sample::scattered(400, 0x1032_0033, 0.05, true, planted_sine);
        let trend = |a: f64, b: f64| 1.0e7 * (1.0 + a - 0.5 * b);
        let mut shifted = Sample::empty();
        for i in 0..sample.y.len() {
            let (a, b) = (sample.x1[i], sample.x2[i]);
            shifted.push(a, b, sample.y[i] + trend(a, b), sample.w[i]);
        }
        let fit = sample.design(2.5, 4).fit_reml().expect("fit");
        let moved = shifted.design(2.5, 4).fit_reml().expect("fit with a trend");
        // The shifted response itself carries rounding of 2e-9.
        let tolerance = 1e-5;
        assert!(
            (moved.log_lambda - fit.log_lambda).abs() <= tolerance,
            "log lambda {} against {}",
            moved.log_lambda,
            fit.log_lambda
        );
        assert!(
            (moved.sigma2 / fit.sigma2 - 1.0).abs() <= tolerance,
            "variance {} against {}",
            moved.sigma2,
            fit.sigma2
        );
        for i in 0..100 {
            let (a, b) = ((i % 10) as f64 / 9.0, (i / 10) as f64 / 9.0);
            let (expected, _) = fit.predict(&[a, b]).expect("prediction");
            let (mean, _) = moved.predict(&[a, b]).expect("prediction");
            assert!(
                (mean - trend(a, b) - expected).abs() <= tolerance,
                "{mean} minus the trend against {expected} at ({a}, {b})"
            );
        }
    }

    /// #2280: the penalized residual survives a planted residual below the rounding of
    /// `y'Wy`.
    ///
    /// The response is `X·c₀ + ρ·e` with `c₀` on the polynomial layer and `e` a unit vector
    /// orthogonal to the column space of the design, so the minimum is `ρ²` at every λ. That
    /// is below one ulp of `y'Wy`, and `y'Wy − c'X'Wy` cannot represent it, which is
    /// asserted first. The reference is the residual of the augmented least-squares problem
    /// `[X; √(λD)]·c ≈ [y; 0]` from its SVD. At a computed `c` the sum of squares exceeds the
    /// minimum by `δ'Aδ ≤ (γ·κ·scale)²`, with `scale = ‖y‖ + σ_max·‖c₀‖`, and rounding moves
    /// it and the reference by `γ·scale` along the residual.
    #[test]
    fn the_penalized_residual_survives_a_value_below_the_rounding_of_ytwy_2280() {
        use gam_linalg::faer_ndarray::FaerSvd;
        use ndarray::{Array2, s};
        let mut sample = Sample::lattice(10);
        let probe = sample.design(2.0, 2);
        let (n, m, q) = (sample.y.len(), probe.m, probe.geometry.nullity());
        assert!(m < n, "the columns need an orthogonal complement");
        let mut design = Array2::<f64>::zeros((n, m));
        for i in 0..n {
            let (columns, values) = probe.row(i);
            for (&column, &value) in columns.iter().zip(values) {
                design[[i, column as usize]] = value;
            }
        }
        let left = |matrix: &Array2<f64>| {
            let (u, sigma, _) = matrix.svd(true, false).expect("SVD");
            (u.expect("left singular vectors"), sigma)
        };
        let u_design = left(&design).0;
        let wobble = Array1::from(sample.y.clone());
        let off_design = &wobble - &u_design.dot(&u_design.t().dot(&wobble));
        let mut c0 = Array1::<f64>::zeros(m);
        c0.slice_mut(s![..q]).fill(1.0);
        let planted = 3.0e-8;
        let norm = off_design.dot(&off_design).sqrt();
        sample.y = (design.dot(&c0) + &off_design * (planted / norm)).to_vec();
        let cascade = sample.design(2.0, 2);
        let moments = cascade.moments(&sample.y);
        let ytwy: f64 = sample.y.iter().map(|y| y * y).sum();
        let y_norm = ytwy.sqrt();

        for log_lambda in [-2.0_f64, 1.0] {
            let mut augmented = Array2::<f64>::zeros((n + m, m));
            augmented.slice_mut(s![..n, ..]).assign(&design);
            for j in 0..m {
                augmented[[n + j, j]] = (log_lambda.exp() * cascade.pen_diag[j]).sqrt();
            }
            let mut target = Array1::<f64>::zeros(n + m);
            target
                .slice_mut(s![..n])
                .assign(&Array1::from(sample.y.clone()));
            let (u, sigma) = left(&augmented);
            let residual = &target - &u.dot(&u.t().dot(&target));
            let reference = residual.dot(&residual);
            let largest = sigma.iter().copied().fold(0.0, f64::max);
            let condition = largest / sigma.iter().copied().fold(f64::INFINITY, f64::min);
            let growth = gam_linalg::roundoff::accumulation_growth((n + m) * m * m);
            let scale = y_norm + largest * (q as f64).sqrt();
            let band = 2.0
                * (2.0 * growth * scale * reference.sqrt()
                    + (growth * condition * scale).powi(2));
            assert!(
                (reference - planted * planted).abs() <= band,
                "the SVD residual {reference:.6e} misses the planted one (band {band:.3e})"
            );

            let fit = cascade.fit_at(log_lambda).expect("fit");
            let explained: f64 = fit.coeff.iter().zip(&moments).map(|(&c, &b)| c * b).sum();
            let closed_form = ytwy - explained;
            assert!(
                (closed_form - reference).abs() > 0.5 * reference,
                "premise: y'Wy − c'X'Wy = {closed_form:.6e} must not represent {reference:.6e}"
            );
            assert!(
                (fit.rss_pen - reference).abs() <= band,
                "penalized residual {:.6e} against {reference:.6e} (band {band:.3e}) at log \
                 lambda {log_lambda}",
                fit.rss_pen
            );
        }
    }

    /// #2628: at the largest design the sample identifies, one more level can still raise the
    /// likelihood; neither an empty column nor the doubling of the levels is the reason.
    ///
    /// The deepest complete level that fits still leaves evidence for the next. So does the
    /// largest design inside that doubling, found by bisecting the radius of an extra level.
    /// The automatic fit reaches the frontier, `n − 3` centers, and either refuses there
    /// with the comparison in hand or returns a fit whose comparison is spent.
    #[test]
    fn the_automatic_fit_reaches_the_identifiability_frontier_2628() {
        let golden = 0.618_033_988_749_894_9_f64;
        let mut low_discrepancy = Sample::empty();
        for row in 0..2_000 {
            let a = ((row + 1) as f64 * golden).fract();
            let b = ((row + 1) as f64 * std::f64::consts::SQRT_2.fract()).fract();
            let noise = (((row + 3) as f64 * golden).fract() - 0.5) * 0.1;
            low_discrepancy.push(a, b, planted_sine(a, b) + noise, 1.0);
        }
        let random = Sample::scattered(240, 0x1032_0008, 0.05, true, planted_sine);
        for (name, sample, levels) in [("random", random, 4), ("quasi", low_discrepancy, 6)] {
            let endpoint = levels as f64;
            let current = sample.design(2.5, levels);
            let next = refined(&current, endpoint);
            assert!(current.num_centers() <= sample.identifiable());
            assert!(next.num_centers() > sample.identifiable());
            let evidence = |fit: &ResidualCascadeFit, wider: &ResidualCascadeDesign| {
                let wider = wider.fit_at(fit.log_lambda).expect("fit at the same lambda");
                level_evidence(fit, &wider).expect("comparison")
            };
            let fit = current.fit_reml().expect("REML fit");
            let comparison = evidence(&fit, &next);
            assert!(comparison.warrants_refinement(), "{name}: {comparison}");

            let (mut lo, mut hi) = (endpoint - 1.0, endpoint);
            for _ in 0..40 {
                let middle = 0.5 * (lo + hi);
                if refined(&current, middle).num_centers() <= sample.identifiable() {
                    lo = middle;
                } else {
                    hi = middle;
                }
            }
            let widest = refined(&current, lo);
            let fit = widest.fit_reml().expect("REML fit of the widest identified design");
            let comparison = evidence(&fit, &refined(&widest, endpoint));
            assert!(comparison.warrants_refinement(), "{name}: {comparison}");

            match sample.fit(2.5) {
                Err(ResidualCascadeError::Underresolved {
                    levels: reached,
                    centers,
                    evidence,
                    obstruction,
                }) => {
                    let evidence = evidence.expect("the level could be formed");
                    assert!(evidence.warrants_refinement(), "{name}: {evidence}");
                    assert_eq!(reached, levels + 1);
                    assert_eq!(centers, sample.identifiable());
                    assert_eq!(
                        obstruction,
                        RefinementObstruction::IdentifiabilityCapacity {
                            candidate_columns: next.m,
                            candidate_penalized_modes: next.num_centers(),
                            identifiable_directions: sample.identifiable(),
                        }
                    );
                }
                Err(other) => panic!("{name}: {other}"),
                Ok(fit) => {
                    let spent = fit.refinement.expect("comparison");
                    assert!(!spent.warrants_refinement(), "{name}: {spent}");
                    assert_eq!(fit.num_centers(), sample.identifiable());
                }
            }
        }
    }

    /// λ is selected on both sides of the identifiability frontier (#2546): 100 rows for fewer
    /// columns, 36 rows under three deeper nets, and a design of 2,038 columns.
    ///
    /// With more columns than the sample identifies, the Schur complement has null modes.
    /// The arithmetic returns rounding for them, and a profile that carried them would have
    /// score enclosures too wide to decompose the λ domain.
    #[test]
    fn auto_reml_certifies_across_the_identifiability_frontier() {
        for (side, levels) in [(10, 2), (6, 4), (6, 5), (6, 6), (45, 6)] {
            let sample = Sample::lattice(side);
            let design = sample.design(2.0, levels);
            let deficient = design.num_centers() > sample.identifiable();
            assert_eq!(deficient, levels > 2, "premise: side {side}, {levels} levels");
            let profile = design.reml_profile().expect("profile");
            assert!(profile.eigenvalue.iter().all(|&theta| theta > 0.0));
            assert!(
                profile.eigenvalue.len() <= sample.identifiable().min(design.num_centers()),
                "side {side}, {levels} levels: {} modes from {} centers and {} identifiable \
                 directions",
                profile.eigenvalue.len(),
                design.num_centers(),
                sample.identifiable()
            );
            let fit = design
                .fit_reml()
                .unwrap_or_else(|error| panic!("side {side}, {levels} levels: {error}"));
            assert!(fit.rss_pen > 0.0 && fit.log_lambda().is_finite());
        }
    }

    #[test]
    fn auto_reml_refuses_past_the_certified_spectrum_budget() {
        let design = Sample::lattice(6).design(2.0, 8);
        assert!(design.m > CERTIFIED_SPECTRUM_MAX, "premise: {} columns", design.m);
        assert!(matches!(
            design.fit_reml(),
            Err(ResidualCascadeError::RemlScoreProofUnavailable { columns, .. })
                if columns == design.m
        ));
        let fixed = design.fit_at(0.0).expect("a fixed lambda needs no spectrum");
        assert_eq!(fixed.log_lambda(), 0.0);
    }

    /// The process's peak resident memory in bytes, where the kernel publishes it.
    fn peak_memory() -> Option<f64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?;
        let kilobytes: f64 = line.trim().trim_end_matches("kB").trim().parse().ok()?;
        Some(kilobytes * 1024.0)
    }

    const PEAK_MEMORY_MARKER: &str = "#2546-peak";

    /// Build the spectrum of one design and print its width and the process's peak memory.
    fn report_spectrum_peak(levels: usize) {
        let design = Sample::lattice(70).design(2.0, levels);
        let modes = design.reml_profile().expect("profile").eigenvalue.len();
        assert!(modes > 0);
        if let Some(peak) = peak_memory() {
            println!("{PEAK_MEMORY_MARKER} {} {peak}", design.m);
        }
    }

    #[test]
    fn zz_child_certified_spectrum_peak_memory_narrow_2546() {
        report_spectrum_peak(6);
    }

    #[test]
    fn zz_child_certified_spectrum_peak_memory_wide_2546() {
        report_spectrum_peak(7);
    }

    /// [`CERTIFIED_SPECTRUM_BYTES_PER_COLUMN_SQUARED`], from which the widest design is
    /// derived, is not less than what building the spectrum takes.
    ///
    /// The peak is a mark of the whole process, so each width runs in a process of its own:
    /// inside the test binary it would include what other test threads allocate. The
    /// difference of the two widths cancels the size of the process itself.
    #[test]
    fn zz_measure_certified_spectrum_peak_memory_2546() {
        if peak_memory().is_none() {
            println!("#2546 the kernel publishes no peak memory; not measured");
            return;
        }
        let exe = std::env::current_exe().expect("path of the test binary");
        let measure = |width: &str| -> (f64, f64) {
            let test = format!(
                "residual_cascade::tests::zz_child_certified_spectrum_peak_memory_{width}_2546"
            );
            let output = std::process::Command::new(&exe)
                .args(["--exact", &test, "--nocapture", "--test-threads=1"])
                .output()
                .expect("child process");
            let stdout = String::from_utf8_lossy(&output.stdout);
            // libtest prints the test's name in front of its output on the same line.
            let reading = stdout
                .split_once(PEAK_MEMORY_MARKER)
                .unwrap_or_else(|| panic!("no reading from {test}: {output:?}"))
                .1;
            let mut numbers = reading
                .split_whitespace()
                .map(|field| field.parse().expect("number in the reading"));
            let columns = numbers.next().expect("columns");
            (columns, numbers.next().expect("peak memory"))
        };
        let (narrow, narrow_peak) = measure("narrow");
        let (wide, wide_peak) = measure("wide");
        assert!(wide > narrow);
        let measured = (wide_peak - narrow_peak) / (wide * wide - narrow * narrow);
        println!("#2546 {narrow} and {wide} columns: {measured:.2} bytes per squared column");
        assert!(
            measured <= CERTIFIED_SPECTRUM_BYTES_PER_COLUMN_SQUARED as f64,
            "building the spectrum takes {measured:.2} bytes per squared column"
        );
    }

    /// The precision of a wide design is sparse enough for its Cholesky factor to stay far
    /// below a dense triangle.
    #[test]
    fn the_cholesky_factor_of_a_wide_design_is_sparse_2546() {
        for levels in [6, 7] {
            let design = Sample::lattice(6).design(2.0, levels);
            let precision = design.precision(1.0).expect("within the entry limit");
            let entries = SparseFactorPlan::new(&precision)
                .expect("symbolic analysis")
                .factor_nnz();
            assert!(
                4 * entries < design.m * (design.m + 1) / 2,
                "{entries} entries in the factor of {} columns",
                design.m
            );
        }
    }

    /// The spectral score λ is selected on is the restricted likelihood of the factorized
    /// fit up to a constant, and its derivative is the slope of that likelihood.
    ///
    /// The slope comes from the factorized likelihood. That carries noise near 1e-12, so
    /// the step is `(3·noise/|S'''|)^{1/3} ≈ 1e-4` and Richardson extrapolation removes the
    /// `h²` term.
    #[test]
    fn the_spectral_score_is_the_factorized_likelihood() {
        let sample = Sample::lattice(6);
        let design = sample.design(2.0, 2);
        let profile = design.reml_profile().expect("profile");
        let score = profile.score().expect("score");
        let direct = |log_lambda: f64| {
            let fit = design.fit_at(log_lambda).expect("fit");
            fit.restricted_loglik + 0.5 * fit.residual_degrees_of_freedom()
        };
        for log_lambda in [-4.0, 0.0, 3.0] {
            let jet = score.evaluate(log_lambda).expect("score");
            let value = direct(log_lambda);
            assert!(
                (jet.value - value).abs() <= f64::EPSILON.sqrt() * (1.0 + value.abs()),
                "score {} against likelihood {value} at {log_lambda}",
                jet.value
            );
            let central =
                |h: f64| (direct(log_lambda + h) - direct(log_lambda - h)) / (2.0 * h);
            let slope = (4.0 * central(0.5e-4) - central(1.0e-4)) / 3.0;
            assert!(
                (jet.derivative - slope).abs() <= f64::EPSILON.sqrt() * (1.0 + slope.abs()),
                "derivative {} against slope {slope} at {log_lambda}",
                jet.derivative
            );
        }
    }

    /// #2759: the Occam term read off two restricted likelihoods is `log det(S/(λd))` of the
    /// candidate columns' Schur complement `S = X₂'W(I − H)X₂ + λd·I`. Here `S` is formed
    /// densely with the narrower fit's factor alone.
    #[test]
    fn the_occam_term_is_the_schur_log_determinant_2759() {
        let sample = Sample::lattice(18);
        let design = sample.design(2.0, 3);
        let wider = refined(&design, 3.0);
        let width = wider.m - design.m;
        assert!(width > 0, "premise: the net offers a level");
        let mut inner = vec![0.0; width * width];
        let mut cross = vec![Array1::<f64>::zeros(design.m); width];
        for i in 0..sample.y.len() {
            let (columns, values) = wider.row(i);
            for (&a, &left) in columns.iter().zip(values) {
                let Some(a) = (a as usize).checked_sub(design.m) else {
                    continue;
                };
                for (&b, &right) in columns.iter().zip(values) {
                    let product = sample.w[i] * left * right;
                    match (b as usize).checked_sub(design.m) {
                        Some(b) => inner[a * width + b] += product,
                        None => cross[a][b as usize] += product,
                    }
                }
            }
        }
        for log_lambda in [-4.0_f64, -1.0, 2.0] {
            let fit = design.fit_at(log_lambda).expect("fit");
            let ridge = log_lambda.exp() * wider.pen_diag[design.m];
            let mut schur = vec![0.0; width * width];
            for a in 0..width {
                let solved = solve_sparse_spd(&fit.factor, &cross[a]).expect("solve");
                for b in 0..width {
                    let projected = cross[b].dot(&solved);
                    schur[a * width + b] = (inner[a * width + b] - projected) / ridge;
                }
                schur[a * width + a] += 1.0;
            }
            let occam = cholesky_logdet(&mut schur, width).expect("Schur log-determinant");
            let wider_fit = wider.fit_at(log_lambda).expect("wider fit");
            let comparison = level_evidence(&fit, &wider_fit).expect("comparison");
            assert!(
                (comparison.occam - occam).abs() <= 1e-9 * width as f64 * occam.max(1.0),
                "occam {} against {occam} at log lambda {log_lambda}",
                comparison.occam
            );
            assert_eq!(
                comparison.warrants_refinement(),
                comparison.gain > comparison.tolerance,
                "{comparison}"
            );
        }
    }

    /// #2759: the cascade stops where the likelihood turns over, and data it has not seen
    /// agree: one more level does not lower the error against the truth.
    ///
    /// Both samples are refined until the design has as many columns as they identify. A
    /// fixed bar of `1e-3·rss` would ask for another level there.
    #[test]
    fn the_refinement_stops_where_the_evidence_turns_over_2759() {
        fn high_frequency(a: f64, b: f64) -> f64 {
            (2.0 * std::f64::consts::TAU * a).sin() * (2.0 * std::f64::consts::TAU * b).cos()
        }
        type Truth = fn(f64, f64) -> f64;
        let cases: [(usize, u64, f64, f64, bool, Truth); 2] = [
            (2000, 0x1032_000C, 0.02, 2.0, false, high_frequency),
            (240, 0x1032_0008, 0.05, 2.5, true, planted_sine),
        ];
        for (n, seed, noise, sobolev_s, weighted, truth) in cases {
            let sample = Sample::scattered(n, seed, noise, weighted, truth);
            let error = |fit: &ResidualCascadeFit| -> f64 {
                let mut squares = 0.0;
                for i in 0..25 {
                    for j in 0..25 {
                        let point = [(i as f64 + 0.5) / 25.0, (j as f64 + 0.5) / 25.0];
                        let (mean, _) = fit.predict(&point).expect("prediction");
                        squares += (mean - truth(point[0], point[1])).powi(2);
                    }
                }
                (squares / 625.0).sqrt()
            };
            match sample.fit(sobolev_s) {
                Ok(fit) => {
                    let spent = fit.refinement.expect("comparison");
                    assert!(
                        !spent.warrants_refinement() && spent.gain <= spent.tolerance,
                        "n={n}: {spent}"
                    );
                    assert!(fit.num_levels() > INITIAL_LEVELS, "premise: it refined");
                    assert_eq!(fit.num_centers(), sample.identifiable(), "premise");

                    let deeper = sample.design(sobolev_s, fit.num_levels() + 1);
                    let deeper_fit = deeper.fit_at(fit.log_lambda).expect("deeper fit");
                    let comparison = level_evidence(&fit, &deeper_fit).expect("comparison");
                    assert!(
                        comparison.gain > 5.0 * 1e-3 * fit.rss_pen,
                        "premise: a fixed bar would ask for more, {comparison}"
                    );
                    assert!(!comparison.warrants_refinement(), "n={n}: {comparison}");
                    // Nor does the deeper design win at another λ.
                    for step in [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0] {
                        let other = deeper.fit_at(fit.log_lambda + step).expect("deeper fit");
                        assert!(
                            other.restricted_loglik <= fit.restricted_loglik,
                            "n={n}: the deeper design wins at log lambda {}",
                            other.log_lambda
                        );
                    }

                    let (stopped, refined) = (error(&fit), error(&deeper_fit));
                    assert!(stopped < 0.2, "premise: the truth is resolved, {stopped}");
                    assert!(
                        refined >= stopped,
                        "n={n}: one more level lowers the error from {stopped} to {refined}"
                    );
                }
                Err(ResidualCascadeError::Underresolved { evidence, .. }) => {
                    let evidence = evidence.expect("the level could be formed");
                    assert!(evidence.warrants_refinement(), "n={n}: {evidence}");
                }
                Err(other) => panic!("n={n}: {other}"),
            }
        }
    }
}
