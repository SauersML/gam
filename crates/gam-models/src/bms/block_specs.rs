use super::gradient_paths::rigid_observed_scale;
use super::*;
use crate::survival::lognormal_kernel::{FrailtyIdentification, frailty_identification};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerEigh, fast_ab, fast_atb};
use gam_linalg::matrix::DenseDesignMatrix;
use gam_linalg::roundoff::{accumulation_growth, factor_singular_band};

// ── Canonical-gauge priority ladder (issue #322) ─────────────────────────────
//
// `canonicalize_for_identifiability_with_operating_scalars` drops a direction two
// blocks share from the block of lower priority. One ordered ladder fixes who
// yields (parametric surfaces > flex deviations, marginal > slope, score_warp >
// link_dev), as in the survival marginal-slope entry.

/// Above the slope surface, so that an affine direction both share leaves the slope.
pub(super) const GAUGE_PRIORITY_MARGINAL: u8 = 150;
pub(super) const GAUGE_PRIORITY_SLOPE: u8 = 120;
/// Above `link_dev`, which is orthogonalised against this block too and so yields first.
pub(super) const GAUGE_PRIORITY_SCORE_WARP_DEV: u8 = 80;
/// Any other deviation block; below the parametric default.
pub(super) const GAUGE_PRIORITY_DEVIATION_DEFAULT: u8 = 70;
pub(super) const GAUGE_PRIORITY_LINK_DEV: u8 = 60;

/// The rows of an ordinary fit, as its two surfaces see them. The predictor of a row is
///
/// ```text
/// η = q·c + s·g·z,   c = √(1 + (s·g)²),   q = M·β_m + o_m,   g = G·β_s + o_s
/// ```
///
/// with the marginal design `M`, the slope design `G` and the scale `s` of a frailty. It bends in
/// `g`, so what a block does to it depends on the coefficients: `c·M` for the marginal one and
/// `(q·s²·g/c + s·z)·G` for the slope.
///
/// The score warp and the link deviation also move the intercept of the row, but only along a
/// direction already in the span of their anchors. The identifiability audit reads their design
/// columns as they are, without a callback.
pub struct BmsSurfaces {
    pub marginal: Arc<Array2<f64>>,
    pub slope: Arc<Array2<f64>>,
    /// Both offsets hold the level that the fit starts from, so the slope is not zero where its
    /// coefficients are.
    pub marginal_offset: Array1<f64>,
    pub slope_offset: Array1<f64>,
    pub z: Arc<Array1<f64>>,
}

impl BmsSurfaces {
    /// The marginal and the slope surface of a fit, with their offsets and the levels they start
    /// from.
    pub(super) fn new(
        [marginal, slope]: [&TermCollectionDesign; 2],
        [marginal_offset, slope_offset]: [&Array1<f64>; 2],
        baseline: (f64, f64),
        z: Arc<Array1<f64>>,
    ) -> Result<Self, String> {
        Ok(Self {
            marginal: marginal.design.try_to_dense_arc("the marginal surface")?,
            slope: slope.design.try_to_dense_arc("the slope surface")?,
            marginal_offset: marginal_offset + baseline.0,
            slope_offset: slope_offset + baseline.1,
            z,
        })
    }

    /// How the predictor of a row moves with `q` and with `g`. Coefficients that `beta` does not
    /// reach are zero: the audit before a fit has none.
    fn row_slopes(&self, row: usize, beta: &[f64], probit_scale: f64) -> [f64; 2] {
        let (beta_m, beta_s) = beta.split_at(beta.len().min(self.marginal.ncols()));
        let beta_s = &beta_s[..beta_s.len().min(self.slope.ncols())];
        let index = |design: &Array2<f64>, offset: &Array1<f64>, beta: &[f64]| {
            offset[row] + design.slice(s![row, ..beta.len()]).dot(&ArrayView1::from(beta))
        };
        let q = index(&self.marginal, &self.marginal_offset, beta_m);
        let g = index(&self.slope, &self.slope_offset, beta_s);
        let c = rigid_observed_scale(g, probit_scale);
        [c, q * probit_scale * probit_scale * g / c + probit_scale * self.z[row]]
    }

    /// The Jacobians of the marginal and of the slope block.
    pub fn jacobians(self) -> [BmsSurfaceJacobian; 2] {
        let surfaces = Arc::new(self);
        [0, 1].map(|surface| BmsSurfaceJacobian { surfaces: Arc::clone(&surfaces), surface })
    }
}

/// What the block of one surface does to the predictor of every row.
pub struct BmsSurfaceJacobian {
    surfaces: Arc<BmsSurfaces>,
    /// 0 for the marginal surface, 1 for the slope.
    surface: usize,
}

impl BmsSurfaceJacobian {
    fn design(&self) -> &Arc<Array2<f64>> {
        [&self.surfaces.marginal, &self.surfaces.slope][self.surface]
    }

    /// The block of this surface, with the penalties of `terms`.
    pub(super) fn block_spec(
        self,
        name: &str,
        gauge_priority: u8,
        terms: &TermCollectionDesign,
        initial_log_lambdas: Array1<f64>,
        initial_beta: Option<Array1<f64>>,
    ) -> ParameterBlockSpec {
        let offsets = [&self.surfaces.marginal_offset, &self.surfaces.slope_offset];
        ParameterBlockSpec {
            name: name.to_string(),
            design: DesignMatrix::Dense(DenseDesignMatrix::from(Arc::clone(self.design()))),
            offset: offsets[self.surface].clone(),
            penalties: terms.penalties_as_penalty_matrix(),
            nullspace_dims: terms.nullspace_dims.clone(),
            initial_log_lambdas,
            initial_beta,
            gauge_priority,
            jacobian_callback: Some(Arc::new(self)),
            ..ParameterBlockSpec::defaults()
        }
    }
}

impl BlockEffectiveJacobian for BmsSurfaceJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let design = self.design();
        let rows = rows.start.min(design.nrows())..rows.end.min(design.nrows());
        let mut jacobian = Array2::<f64>::zeros((rows.len(), design.ncols()));
        for (row, mut out) in rows.zip(jacobian.rows_mut()) {
            // σ moves during an outer search, so its scale is read here and not kept.
            let slopes = self.surfaces.row_slopes(row, state.beta, state.probit_frailty_scale);
            out.assign(&(&design.row(row) * slopes[self.surface]));
        }
        Ok(jacobian)
    }

    /// The family reads both designs at their raw width and refuses other coefficients, and the
    /// blocks carry those designs, so a column the canonicalizer dropped would be missing there. A
    /// slope of an intercept alone is such a column: it aliases the marginal intercept, and without
    /// it the block would have none. The Jeffreys curvature holds the weak direction instead.
    fn locks_raw_width_reduction(&self) -> bool {
        true
    }
}

/// The slope surface in the basis in which the data tell it from the marginal one: the map `T`
/// (`p_g × r`, orthonormal columns) with the design `G·T`, the penalties `TᵀST` and the slope
/// `β_slope = T·β'`.
///
/// The slope's channel `diag(f)·G·β_s` can overlap the marginal one `diag(c)·M·β_m` in the row metric
/// `W` of the likelihood, and the joint Hessian is nearly singular along what they share. At the rigid
/// pilot the two channels are
///
/// ```text
///     M_eff = diag(c)·M,   c_i = √(1 + (s·g_i)²)
///     G_eff = diag(f)·G,   f_i = q_i·s²·g_i/c_i + s·z_i
/// ```
///
/// and the part of the slope's channel that is `W`-orthogonal to the marginal one has the Gram
///
/// ```text
///     Gtt = G_effᵀWG_eff − (G_effᵀWM_eff)(M_effᵀWM_eff)⁺(M_effᵀWG_eff).
/// ```
///
/// A direction is confounded where `μ = 0` in `Gtt v = μ C v`, `C = G_effᵀWG_eff`: the marginal span
/// explains all it does. `T` spans the others ([`reduced_slope_transform_effective`]).
///
/// It is a map of coefficients and no new design `C̃ = C − M·B`, because the row kernel reads `G·β_s`
/// from the family's own slope design and would not see one.
#[derive(Debug, Clone)]
pub(super) struct ReducedSlopeReparam {
    pub(super) transform: Array2<f64>,
}

impl ReducedSlopeReparam {
    #[inline]
    pub(super) fn original_cols(&self) -> usize {
        self.transform.nrows()
    }

    #[inline]
    pub(super) fn reduced_cols(&self) -> usize {
        self.transform.ncols()
    }

}

/// The map from the fitted to the saved coefficients: `T` on the slope block, the identity elsewhere.
pub(super) fn reduced_slope_saved_frame(
    reparam: &ReducedSlopeReparam,
    blocks: &[gam_solve::model_types::FittedBlock],
) -> Result<gam_problem::Gauge, String> {
    let slope_width = blocks.get(1).map(|block| block.beta.len());
    if slope_width != Some(reparam.reduced_cols()) {
        return Err(format!(
            "reduced slope reparam: the fitted slope block has width {slope_width:?}, the \
             reduced basis has {}",
            reparam.reduced_cols()
        ));
    }
    let transforms: Vec<Array2<f64>> = blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            if index == 1 {
                reparam.transform.clone()
            } else {
                Array2::eye(block.beta.len())
            }
        })
        .collect();
    Ok(gam_problem::Gauge::from_block_transforms(&transforms))
}

/// The basis in which the slope is fitted, or `None` where the data tell every slope direction from
/// the marginal surface and it keeps its own. A slope of which they tell no direction is refused:
/// only the sum of the two surfaces is identified, and what a fit reported of either would be the
/// penalties' choice.
pub(super) fn build_reduced_slope_reparam(
    surfaces: &BmsSurfaces,
    row_metric: &Array1<f64>,
    probit_scale: f64,
) -> Result<Option<ReducedSlopeReparam>, String> {
    match reduced_slope_transform_effective(surfaces, row_metric, probit_scale)? {
        ReducedSlopeOutcome::Reduced(transform) => {
            Ok(Some(ReducedSlopeReparam { transform }))
        }
        ReducedSlopeOutcome::FullRank => Ok(None),
        ReducedSlopeOutcome::FullyConfounded => Err(
            "BMS score-slope block is fully confounded with the marginal index: every \
             effective slope direction diag(f)·G·v is W-explained by the effective \
             marginal span at the rigid pilot, so the data identify only the sum of the \
             marginal and score-slope surfaces and the smoothing penalty would select an \
             arbitrary decomposition between them. Refusing to fit; remove the score-slope \
             terms or supply covariates that separate them from the marginal index."
                .to_string(),
        ),
        ReducedSlopeOutcome::VanishingMetric => Err(
            "BMS score-slope confound audit has no geometry: the rigid pilot's probit row \
             metric vanishes on every row where the marginal or score-slope design is \
             supported, so neither surface is measured at the pilot and no confound between \
             them can be decided."
                .to_string(),
        ),
    }
}

/// Whether the likelihood identifies a learned Gaussian-shift frailty (gam#3059, gam#2938).
///
/// A row reads the frailty only through the observed slope `s(σ)·g(x)`, `s = 1/√(1+σ²)`, on every
/// route: the anchor solves `Σ_m w_m Φ(a + s·g·u_m) = Φ(q)` and the row is `Φ(a + s·g·z)`. The slope is
/// `g = o + G·β` with the fixed part `o_i = baseline + slope_offset_i`. That is the question of the
/// survival marginal slope, and [`frailty_identification`] answers it for both, on `G` and `o`.
pub(crate) fn learned_frailty_identification(
    slope: ArrayView2<'_, f64>,
    slope_offset: &Array1<f64>,
    baseline_slope: f64,
) -> Result<FrailtyIdentification, String> {
    let fixed = slope_offset.mapv(|offset| offset + baseline_slope);
    frailty_identification(&[slope], fixed.view())
}

/// What the audit of the slope against the marginal surface found.
#[derive(Debug)]
pub(crate) enum ReducedSlopeOutcome {
    /// The data tell every direction of the slope; it keeps its design.
    FullRank,
    /// They tell these, `T` (`p_g × r`, `0 < r < p_g`).
    Reduced(Array2<f64>),
    /// They tell none, only a sum of the two surfaces. The raw design would let the penalties choose how
    /// to divide it, and report that as an estimate.
    FullyConfounded,
    /// The row metric is zero wherever either design is not, so nothing was compared (#3217).
    VanishingMetric,
}

/// The audit of [`ReducedSlopeReparam`] at the rigid pilot, whose coefficients are zero.
///
/// `μ = sin²θ` for the principal angles `θ` between the two spans, the share of a direction's effect that
/// the marginal span does not explain. It is taken from the angles and never from the Grams, which
/// square them (gam#3045):
///
/// 1. each span gets an orthonormal basis from the thin SVD of its weighted design with unit columns,
///    so the units of a column (`G → G·D`) change neither a `μ` nor a kept image;
/// 2. a direction of the slope with `C v = 0` has no curvature and drops first;
/// 3. the singular values of the slope's basis less its projection on the marginal one are the sines.
///
/// The bases are resolved at the SVD's backward error, [`factor_singular_band`]. Which direction drops is
/// not a test of its angle against that band. The fit reads the curvature `sin²θ_k` that the joint
/// Hessian has along `u_k = [a_k; v_k]`, where `v_k` reaches the slope's image and `a_k` takes out its
/// marginal part, and it forms it as sums over `n` rows, within `γ_n·‖|J|·|u_k|‖²` of exact. Inside that
/// band and twice the rounding of the sine, the Hessian cannot tell the direction from a null one,
/// however far its sine is above `max(n, k)·ε`; above it, the inner solve can use the curvature.
/// `|J|·|u_k|` does not see the units of a column either.
///
/// The kept directions are `C`-orthogonal to the dropped ones, so the split has no coordinates in it.
pub(super) fn reduced_slope_transform_effective(
    surfaces: &BmsSurfaces,
    row_metric: &Array1<f64>,
    probit_scale: f64,
) -> Result<ReducedSlopeOutcome, String> {
    use gam_linalg::faer_ndarray::FaerSvd;

    let BmsSurfaces { marginal, slope, marginal_offset, slope_offset, z } = surfaces;
    let n = marginal.nrows();
    let others = [slope.nrows(), marginal_offset.len(), slope_offset.len(), z.len()];
    if others.iter().chain([&row_metric.len()]).any(|&rows| rows != n) {
        return Err(format!(
            "reduced slope reparam: the marginal design has {n} rows, the slope design, the two \
             offsets and z have {others:?} and the row metric {}",
            row_metric.len()
        ));
    }
    let p_m = marginal.ncols();
    let p_g = slope.ncols();
    if p_m == 0 || p_g == 0 {
        return Ok(ReducedSlopeOutcome::FullRank);
    }
    if row_metric.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(
            "reduced slope reparam requires a finite non-negative row metric".to_string(),
        );
    }

    // √W·M_eff and √W·G_eff.
    let mut m_eff = Array2::<f64>::zeros((n, p_m));
    let mut g_eff = Array2::<f64>::zeros((n, p_g));
    for i in 0..n {
        let root_w = row_metric[i].sqrt();
        let [c_i, f_i] = surfaces.row_slopes(i, &[], probit_scale);
        for j in 0..p_m {
            m_eff[[i, j]] = root_w * c_i * marginal[[i, j]];
        }
        for j in 0..p_g {
            g_eff[[i, j]] = root_w * f_i * slope[[i, j]];
        }
    }
    if m_eff.iter().chain(g_eff.iter()).any(|v| !v.is_finite()) {
        return Err(
            "reduced slope reparam: the effective pilot Jacobians are non-finite".to_string(),
        );
    }
    let (marginal_basis, marginal_coefficients) =
        equilibrated_range_basis(&m_eff, factor_singular_band(n, p_m, 1.0))?;
    let (slope_basis, slope_coefficients) =
        equilibrated_range_basis(&g_eff, factor_singular_band(n, p_g, 1.0))?;
    if slope_basis.ncols() == 0 {
        // An empty marginal image too: the metric measured neither surface (#3217).
        if marginal_basis.ncols() == 0 {
            return Ok(ReducedSlopeOutcome::VanishingMetric);
        }
        return Ok(ReducedSlopeOutcome::FullyConfounded);
    }
    let cosines = (marginal_basis.ncols() > 0).then(|| fast_atb(&marginal_basis, &slope_basis));
    let residual = match cosines.as_ref() {
        Some(cosines) => &slope_basis - &marginal_basis.dot(cosines),
        None => slope_basis.clone(),
    };
    let (_, sines, angle_vt) = residual
        .svd(false, true)
        .map_err(|e| format!("reduced slope reparam: principal-angle SVD failed: {e:?}"))?;
    let angle_vt = angle_vt.ok_or_else(|| {
        "reduced slope reparam: principal-angle SVD returned no right vectors".to_string()
    })?;
    // `u_k = [a_k; v_k]`: `v_k = V_Y·q_k` reaches the unit image `U_Y·q_k` of the slope and
    // `a_k = −V_X·(U_Xᵀ·U_Y)·q_k` takes out its marginal part, so `J·u_k` is the residual image.
    let rotation = angle_vt.t().to_owned();
    let slope_directions = fast_ab(&slope_coefficients, &rotation);
    let marginal_directions = match cosines.as_ref() {
        Some(cosines) => -fast_ab(&marginal_coefficients, &fast_ab(cosines, &rotation)),
        None => Array2::<f64>::zeros((p_m, rotation.ncols())),
    };
    // `‖|J|·|u_k|‖²`.
    let mut absolute_curvature = vec![0.0_f64; rotation.ncols()];
    for row in 0..n {
        for (k, total) in absolute_curvature.iter_mut().enumerate() {
            let mut image = 0.0;
            for j in 0..p_m {
                image += m_eff[[row, j]].abs() * marginal_directions[[j, k]].abs();
            }
            for j in 0..p_g {
                image += g_eff[[row, j]].abs() * slope_directions[[j, k]].abs();
            }
            *total += image * image;
        }
    }
    // Each sine is known to the SVD's backward error on `‖R‖ ≤ 1`, and its square to twice that.
    let sine_rounding = factor_singular_band(n, slope_basis.ncols(), 1.0);
    let kept: Vec<usize> = (0..sines.len())
        .filter(|&k| {
            let formation = accumulation_growth(n) * absolute_curvature[k];
            sines[k] * sines[k] > formation + 2.0 * sine_rounding
        })
        .collect();
    let r = kept.len();
    if r == p_g {
        return Ok(ReducedSlopeOutcome::FullRank);
    }
    if r == 0 {
        return Ok(ReducedSlopeOutcome::FullyConfounded);
    }
    // The kept directions in raw coefficients, then an orthonormal basis of their span.
    let mut kept_angles = Array2::<f64>::zeros((slope_basis.ncols(), r));
    for (out_col, &k) in kept.iter().enumerate() {
        kept_angles.column_mut(out_col).assign(&angle_vt.row(k));
    }
    let directions = fast_ab(&slope_coefficients, &kept_angles);
    let (transform, _, _) = directions
        .svd(true, false)
        .map_err(|e| format!("reduced slope reparam: reduced-basis SVD failed: {e:?}"))?;
    let transform = transform.ok_or_else(|| {
        "reduced slope reparam: reduced-basis SVD returned no left vectors".to_string()
    })?;
    if transform.dim() != (p_g, r) || transform.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "reduced slope reparam: reduced transform is {:?}, expected finite {p_g}x{r}",
            transform.dim()
        ));
    }
    Ok(ReducedSlopeOutcome::Reduced(transform))
}

/// An orthonormal basis `U` (`n × r`) of the range of `A` and the map `V` (`p × r`) with `A·V = U`, from
/// the SVD of `A` with unit columns. A zero column is a null direction, and so is a singular value of at
/// most `band·σ_max`.
fn equilibrated_range_basis(
    a: &Array2<f64>,
    band: f64,
) -> Result<(Array2<f64>, Array2<f64>), String> {
    use gam_linalg::faer_ndarray::FaerSvd;

    let (n, p) = a.dim();
    let live: Vec<(usize, f64)> = (0..p)
        .map(|j| (j, a.column(j).dot(&a.column(j)).sqrt()))
        .filter(|&(_, norm)| norm > 0.0)
        .collect();
    if live.is_empty() {
        return Ok((Array2::zeros((n, 0)), Array2::zeros((p, 0))));
    }
    let mut unit = Array2::<f64>::zeros((n, live.len()));
    for (col, &(j, norm)) in live.iter().enumerate() {
        unit.column_mut(col).assign(&(&a.column(j) / norm));
    }
    let (u, sigma, vt) = unit
        .svd(true, true)
        .map_err(|e| format!("reduced slope reparam: range-basis SVD failed: {e:?}"))?;
    let (u, vt) = u.zip(vt).ok_or_else(|| {
        "reduced slope reparam: range-basis SVD returned no singular vectors".to_string()
    })?;
    let sigma_max = sigma.iter().copied().fold(0.0_f64, f64::max);
    let rank = sigma.iter().filter(|&&s| s > band * sigma_max).count();
    let order: Vec<usize> = {
        let mut order: Vec<usize> = (0..sigma.len()).collect();
        order.sort_by(|&x, &y| sigma[y].total_cmp(&sigma[x]));
        order.truncate(rank);
        order
    };
    let mut basis = Array2::<f64>::zeros((n, rank));
    let mut coefficients = Array2::<f64>::zeros((p, rank));
    for (out_col, &k) in order.iter().enumerate() {
        basis.column_mut(out_col).assign(&u.column(k));
        for (col, &(j, norm)) in live.iter().enumerate() {
            coefficients[[j, out_col]] = vt[[k, col]] / (norm * sigma[k]);
        }
    }
    Ok((basis, coefficients))
}

/// The slope surface at the reduced width: the design `G·T` and every penalty `TᵀST`, each with the null
/// space that it has there, which the log-determinant of the criterion counts.
pub(super) fn reparameterize_slope_design_reduced(
    slope_design: &TermCollectionDesign,
    reparam: &ReducedSlopeReparam,
) -> Result<TermCollectionDesign, String> {
    let g = slope_design
        .design
        .try_to_dense_arc("reparameterize_slope_design_reduced::slope")?;
    let p_g = g.ncols();
    if p_g != reparam.original_cols() {
        return Err(format!(
            "reduced slope reparam width mismatch: design has {p_g} cols, transform expects {}",
            reparam.original_cols()
        ));
    }
    let t = &reparam.transform;
    let r = reparam.reduced_cols();
    let g_reduced = fast_ab(&g, t);

    let mut new_penalties: Vec<gam_terms::smooth::BlockwisePenalty> =
        Vec::with_capacity(slope_design.penalties.len());
    let mut new_nullspace_dims: Vec<usize> = Vec::with_capacity(slope_design.penalties.len());
    for bp in &slope_design.penalties {
        let mut full = Array2::<f64>::zeros((p_g, p_g));
        full.slice_mut(s![bp.col_range.clone(), bp.col_range.clone()])
            .assign(&bp.local);
        let st = fast_ab(&full, t); // p_g × r
        let mut s_reduced = fast_atb(t, &st); // r × r
        s_reduced = (&s_reduced + &s_reduced.t()) * 0.5;
        // The rank is counted on the criterion's own positive eigenspace, so that the declared null space
        // is the one its log-determinant leaves out.
        let (evals, _) = s_reduced
            .eigh(Side::Lower)
            .map_err(|e| format!("reduced slope penalty eigendecomposition failed: {e:?}"))?;
        let threshold = gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(
            evals
                .as_slice()
                .ok_or_else(|| "reduced slope penalty eigenvalues are not contiguous".to_string())?,
        );
        let rank = evals.iter().filter(|&&v| v > threshold).count();
        let nullspace_dim = r.saturating_sub(rank);
        new_penalties.push(gam_terms::smooth::BlockwisePenalty::new(0..r, s_reduced));
        new_nullspace_dims.push(nullspace_dim);
    }

    let new_design = DesignMatrix::Dense(DenseDesignMatrix::from(g_reduced));
    // `T` mixes the columns of all terms, so none of them has a range of its own any more.
    Ok(TermCollectionDesign {
        design: new_design,
        // A fixed function of the row, which no change of coefficients moves.
        affine_offset: slope_design.affine_offset.clone(),
        penalties: new_penalties,
        nullspace_dims: new_nullspace_dims,
        penaltyinfo: Vec::new(),
        linear_constraints: None,
        intercept_range: 0..0,
        linear_ranges: Vec::new(),
        linear_function_masses: Vec::new(),
        random_effect_ranges: Vec::new(),
        exchangeable_ranges: Vec::new(),
        curve_averages: Vec::new(),
        random_effect_cells: Vec::new(),
        smooth: gam_terms::smooth::SmoothDesign {
            term_designs: Vec::new(),
            terms: Vec::new(),
        },
    })
}

pub(crate) fn build_deviation_aux_blockspec(
    name: &str,
    prepared: &DeviationPrepared,
    rho: Array1<f64>,
    beta_hint: Option<Array1<f64>>,
) -> Result<ParameterBlockSpec, String> {
    let mut block = prepared.block.clone();
    block.initial_log_lambdas = Some(rho);
    let candidate_beta = beta_hint.or_else(|| Some(Array1::<f64>::zeros(block.design.ncols())));
    block.initial_beta = candidate_beta
        .map(|beta| {
            let zero = Array1::<f64>::zeros(beta.len());
            project_monotone_feasible_beta(&prepared.runtime, &zero, &beta, name)
        })
        .transpose()?;
    let mut spec = block.intospec(name)?;
    // A deviation changes the shape on top of the parametric blocks and yields what it shares with one.
    spec.gauge_priority = match name {
        "link_dev" => GAUGE_PRIORITY_LINK_DEV,
        "score_warp_dev" => GAUGE_PRIORITY_SCORE_WARP_DEV,
        _ => GAUGE_PRIORITY_DEVIATION_DEFAULT,
    };
    Ok(spec)
}

pub(crate) fn push_deviation_aux_blockspecs(
    blocks: &mut Vec<ParameterBlockSpec>,
    rho: &Array1<f64>,
    cursor: &mut usize,
    score_warp_prepared: Option<&DeviationPrepared>,
    link_dev_prepared: Option<&DeviationPrepared>,
    score_warp_beta_hint: Option<Array1<f64>>,
    link_dev_beta_hint: Option<Array1<f64>>,
) -> Result<(), String> {
    fn take_rho_slice(
        rho: &Array1<f64>,
        cursor: &mut usize,
        count: usize,
        block_name: &str,
    ) -> Result<Array1<f64>, String> {
        let start = *cursor;
        let end = start.checked_add(count).ok_or_else(|| {
            format!("{block_name} penalty-rho range overflow: start={start}, count={count}")
        })?;
        if end > rho.len() {
            return Err(format!(
                "{block_name} penalty-rho range {start}..{end} exceeds rho length {}",
                rho.len()
            ));
        }
        let slice = rho.slice(s![start..end]).to_owned();
        *cursor = end;
        Ok(slice)
    }

    if let Some(prepared) = score_warp_prepared {
        let rho_h = take_rho_slice(
            rho,
            cursor,
            prepared.block.penalties.len(),
            "score_warp_dev",
        )?;
        blocks.push(build_deviation_aux_blockspec(
            "score_warp_dev",
            prepared,
            rho_h,
            score_warp_beta_hint,
        )?);
    }
    if let Some(prepared) = link_dev_prepared {
        let rho_w = take_rho_slice(rho, cursor, prepared.block.penalties.len(), "link_dev")?;
        blocks.push(build_deviation_aux_blockspec(
            "link_dev",
            prepared,
            rho_w,
            link_dev_beta_hint,
        )?);
    }
    Ok(())
}

#[cfg(test)]
mod deviation_penalty_layout_tests {
    use super::*;

    fn prepared_with_penalty_orders(orders: Vec<usize>) -> DeviationPrepared {
        let seed = Array1::linspace(-1.0, 1.0, 48);
        let config = DeviationBlockConfig {
            degree: 3,
            num_internal_knots: 6,
            penalty_order: *orders.first().expect("test requires a penalty order"),
            penalty_orders: orders,
            double_penalty: false,
            monotonicity_eps: 0.0,
        };
        build_score_warp_deviation_block_from_seed(&seed, &config)
            .expect("test deviation block must build")
    }

    #[test]
    fn composed_score_link_rho_layout_advances_by_emitted_counts_2315() {
        // Unequal component counts and disjoint sentinels: a length-only assertion cannot detect a
        // cursor that link_dev fails to advance, after which the next consumer reuses link_dev's
        // first rho coordinate.
        let score_warp = prepared_with_penalty_orders(vec![1, 2]);
        let link_dev = prepared_with_penalty_orders(vec![1, 2, 3]);
        assert_eq!(score_warp.block.penalties.len(), 2);
        assert_eq!(link_dev.block.penalties.len(), 3);

        // Coordinate zero stands for an already-consumed core penalty. The final
        // coordinate belongs to whoever reads after the deviation blocks.
        let rho = Array1::from_vec(vec![-101.0, 11.0, 12.0, 21.0, 22.0, 23.0, 31.0]);
        let mut cursor = 1usize;
        let mut blocks = Vec::new();
        push_deviation_aux_blockspecs(
            &mut blocks,
            &rho,
            &mut cursor,
            Some(&score_warp),
            Some(&link_dev),
            None,
            None,
        )
        .expect("composed deviation layout must be realized");

        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].name, "score_warp_dev");
        assert_eq!(
            blocks[0].initial_log_lambdas.as_slice(),
            Some(&[11.0, 12.0][..])
        );
        assert_eq!(blocks[1].name, "link_dev");
        assert_eq!(
            blocks[1].initial_log_lambdas.as_slice(),
            Some(&[21.0, 22.0, 23.0][..])
        );
        assert_eq!(
            cursor, 6,
            "the next consumer must start after every emitted deviation penalty"
        );

    }
}

#[cfg(test)]
mod tests;
