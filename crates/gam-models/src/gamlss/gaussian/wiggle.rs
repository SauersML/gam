// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;

use gam_row_macros::row_program;

pub(crate) struct GaussianLocationScaleWiggleGeometry {
    pub(crate) basis: Array2<f64>,
    pub(crate) basis_d1: Array2<f64>,
    pub(crate) basis_d2: Array2<f64>,
    pub(crate) basis_d3: Array2<f64>,
    pub(crate) dq_dq0: Array1<f64>,
    pub(crate) d2q_dq02: Array1<f64>,
    pub(crate) d3q_dq03: Array1<f64>,
    pub(crate) d4q_dq04: Array1<f64>,
}

// The normalized Gaussian row loss `log σ + ½((y − q)/σ)²` in the Taylor
// coordinates of the wiggle at the row's `q0` (see [`binomial_ls_wiggle_loss`]).
// `ratio` is `σ(η + δ)/σ(η) = (1 − κ) + κ·e^δ`, whose derivatives are all `κ`, and
// `residual` is `(y − q)/σ` at the row.
row_program! {
    pub(crate) fn gaussian_wiggle_loss(
        q0, eta_ls, wiggle_0, wiggle_1, wiggle_2, wiggle_3;
        slope, warp_2, warp_3, warp_4, residual, neg_inv_sigma, kappa, obs_weight
    )
    emit [order2, third, fourth];
    leaves { taylor => supplied }
    witnesses [];
    {
        let warped = compose(taylor, q0, 0.0, slope, warp_2, warp_3, warp_4);
        let w0 = compose(taylor, wiggle_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w1 = compose(taylor, wiggle_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w2 = compose(taylor, wiggle_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w3 = compose(taylor, wiggle_3, 0.0, 1.0, 0.0, 0.0, 0.0);
        let linear = compose(taylor, q0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let quadratic = compose(taylor, q0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let cubic = compose(taylor, q0, 0.0, 0.0, 0.0, 1.0, 0.0);
        let bent = add(mul(w2, quadratic), mul(w3, cubic));
        let q = add(warped, add(w0, add(mul(w1, linear), bent)));
        let unscaled = compose(taylor, q, residual, neg_inv_sigma, 0.0, 0.0, 0.0);
        let ratio = compose(taylor, eta_ls, 1.0, kappa, kappa, kappa, kappa);
        let log_ratio = compose(taylor, ratio, 0.0, 1.0, -1.0, 2.0, -6.0);
        let inverse_ratio = compose(taylor, ratio, 1.0, -1.0, 2.0, -6.0, 24.0);
        let standardized = mul(unscaled, inverse_ratio);
        let half_square = scale(mul(standardized, standardized), 0.5);
        return scale(add(log_ratio, half_square), obs_weight);
    }
}

/// One row of [`gaussian_wiggle_loss`] at the current coefficients, where the
/// wiggle channels are zero.
#[derive(Clone, Copy)]
pub(crate) struct GaussianWiggleRow {
    /// Derivatives one to four of `q` in `q0`.
    warp: [f64; 4],
    residual: f64,
    inv_sigma: f64,
    kappa: f64,
    obs_weight: f64,
}

impl ChannelRow<6> for GaussianWiggleRow {
    const TAYLOR_ORDER: [i32; 6] = [-1, 0, 0, 1, 2, 3];

    fn gradient_hessian(&self) -> ([f64; 6], [[f64; 6]; 6]) {
        let [d1, d2, d3, d4] = self.warp;
        let (_, gradient, hessian, _) = gaussian_wiggle_loss_order2(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, d1, d2, d3, d4,
            self.residual, -self.inv_sigma, self.kappa, self.obs_weight,
        );
        (gradient, hessian)
    }

    fn third(&self, z: &[f64; 6]) -> [[f64; 6]; 6] {
        let [d1, d2, d3, d4] = self.warp;
        gaussian_wiggle_loss_third_contracted(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, d1, d2, d3, d4,
            self.residual, -self.inv_sigma, self.kappa, self.obs_weight, z,
        )
    }

    fn fourth(&self, z: &[f64; 6], w: &[f64; 6]) -> [[f64; 6]; 6] {
        let [d1, d2, d3, d4] = self.warp;
        gaussian_wiggle_loss_fourth_contracted(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, d1, d2, d3, d4,
            self.residual, -self.inv_sigma, self.kappa, self.obs_weight, z, w,
        )
    }
}

impl WiggleRowFamily<6> for GaussianLocationScaleWiggleFamily {
    type Row = GaussianWiggleRow;

    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<WiggleRows<GaussianWiggleRow>, String> {
        validate_block_count::<GamlssError>(
            "GaussianLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        let q0 = &block_states[Self::BLOCK_MU].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let betaw = &block_states[Self::BLOCK_WIGGLE].beta;
        let n = self.y.len();
        if q0.len() != n || etaw.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "GaussianLocationScaleWiggleFamily input size mismatch".to_string(),
            }
            .into());
        }
        let scalars = self.get_or_compute_row_scalars(&(q0 + etaw), eta_ls)?;
        let (basis, warp) = self.wiggle_taylor(q0.view(), betaw.view(), directions + 2)?;
        let rows = warp.into_iter().enumerate().map(|(i, warp)| GaussianWiggleRow {
            warp,
            residual: scalars.standardized_residual[i],
            inv_sigma: scalars.inv_sigma[i],
            kappa: scalars.kappa[i],
            obs_weight: scalars.obs_weight[i],
        });
        Ok(WiggleRows {
            rows: rows.collect(),
            basis,
        })
    }
}

#[derive(Clone)]
pub struct GaussianLocationScaleWiggleFamily {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub mu_design: Option<DesignMatrix>,
    pub log_sigma_design: Option<DesignMatrix>,
    /// Lower bound b on σ in the units of `y` for σ = b + exp(η); see
    /// `GaussianLocationScaleFamily::sigma_floor`.
    pub sigma_floor: f64,
    pub wiggle_knots: Array1<f64>,
    pub wiggle_degree: usize,
    /// Resource policy threaded into PsiDesignMap construction (and any other
    /// per-call materialization decision) made during exact-Newton joint psi
    /// derivative evaluation. Defaults to `ResourcePolicy::default_library()`
    /// when the family is built without an explicit policy.
    pub policy: gam_runtime::resource::ResourcePolicy,
    /// Whether this member's Jeffreys/Firth prior is armed. A fit arms it only
    /// on the unarmed fit's own evidence, through
    /// `fit_custom_family_arming_on_evidence` (#979).
    pub(crate) jeffreys_armed: bool,
}

impl MonotoneWiggleFamily for GaussianLocationScaleWiggleFamily {
    fn wiggle_knots(&self) -> &Array1<f64> {
        &self.wiggle_knots
    }

    fn wiggle_degree(&self) -> usize {
        self.wiggle_degree
    }
}

impl crate::custom_family::JeffreysArming for GaussianLocationScaleWiggleFamily {
    fn with_jeffreys_armed(
        &self,
        evidence: Option<&gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    ) -> Self {
        Self {
            jeffreys_armed: evidence.is_some(),
            ..self.clone()
        }
    }
}

impl GaussianLocationScaleWiggleFamily {
    pub const BLOCK_MU: usize = 0;
    pub const BLOCK_LOG_SIGMA: usize = 1;
    pub const BLOCK_WIGGLE: usize = 2;

    pub(crate) fn exact_joint_supported(&self) -> bool {
        self.mu_design.is_some() && self.log_sigma_design.is_some()
    }

    pub(crate) fn wiggle_geometry(
        &self,
        q0: ArrayView1<'_, f64>,
        beta_link_wiggle: ArrayView1<'_, f64>,
    ) -> Result<GaussianLocationScaleWiggleGeometry, String> {
        let basis = self.wiggle_design(q0)?;
        let basis_d1 = self.wiggle_basiswith_options(q0, BasisOptions::first_derivative())?;
        let basis_d2 = self.wiggle_basiswith_options(q0, BasisOptions::second_derivative())?;
        let basis_d3 = self.wiggle_d3basis_constrained(q0)?;
        let dq_dq0 = self.wiggle_dq_dq0(q0, beta_link_wiggle)?;
        let d2q_dq02 = self.wiggle_d2q_dq02(q0, beta_link_wiggle)?;
        let d3q_dq03 = self.wiggle_d3q_dq03(q0, beta_link_wiggle)?;
        let d4q_dq04 = self.wiggle_d4q_dq04(q0, beta_link_wiggle)?;
        Ok(GaussianLocationScaleWiggleGeometry {
            basis,
            basis_d1,
            basis_d2,
            basis_d3,
            dq_dq0,
            d2q_dq02,
            d3q_dq03,
            d4q_dq04,
        })
    }

    pub(crate) fn get_or_compute_row_scalars(
        &self,
        q: &Array1<f64>,
        eta_ls: &Array1<f64>,
    ) -> Result<Arc<GaussianJointRowScalars>, String> {
        Ok(Arc::new(gaussian_jointrow_scalars(
            &self.y,
            q,
            eta_ls,
            &self.weights,
            self.sigma_floor,
        )?))
    }

    pub(crate) fn exact_joint_dense_block_designs<'a>(
        &'a self,
        specs: Option<&'a [ParameterBlockSpec]>,
    ) -> Result<Option<(Cow<'a, Array2<f64>>, Cow<'a, Array2<f64>>)>, String> {
        exact_joint_locscale_block_designs(
            (self.mu_design.as_ref(), self.log_sigma_design.as_ref()),
            specs,
            3,
            "GaussianLocationScaleWiggleFamily",
            "GaussianLocationScaleWiggle",
            Self::BLOCK_MU,
            Self::BLOCK_LOG_SIGMA,
            "mu",
            &self.policy.material_policy(),
        )
    }
}

/// Row coefficients of the second-order joint ψ terms.
pub(crate) struct GlsWiggleSecondDirCoeffs {
    pub(crate) objective_uv: Array1<f64>,
    pub(crate) coeff_mm_base: Array1<f64>,
    pub(crate) coeff_mm_u: Array1<f64>,
    pub(crate) coeff_mm_v: Array1<f64>,
    pub(crate) coeff_mm_uv: Array1<f64>,
    pub(crate) coeff_ml_base: Array1<f64>,
    pub(crate) coeff_ml_u: Array1<f64>,
    pub(crate) coeff_ml_v: Array1<f64>,
    pub(crate) coeff_ml_uv: Array1<f64>,
    pub(crate) coeff_ll_base: Array1<f64>,
    pub(crate) coeff_ll_u: Array1<f64>,
    pub(crate) coeff_ll_v: Array1<f64>,
    pub(crate) coeff_ll_uv: Array1<f64>,
    pub(crate) mean_wiggle_base: Array1<f64>,
    pub(crate) a_u: Array1<f64>,
    pub(crate) a_v: Array1<f64>,
    pub(crate) a_uv: Array1<f64>,
    pub(crate) c_u: Array1<f64>,
    pub(crate) c_v: Array1<f64>,
    pub(crate) c_uv: Array1<f64>,
    pub(crate) gradient_ls_base: Array1<f64>,
    pub(crate) gradient_ls_u: Array1<f64>,
    pub(crate) gradient_ls_v: Array1<f64>,
    pub(crate) gradient_ls_uv: Array1<f64>,
    pub(crate) l_u: Array1<f64>,
    pub(crate) l_v: Array1<f64>,
    pub(crate) l_uv: Array1<f64>,
    pub(crate) hessian_mm_base: Array1<f64>,
    pub(crate) gradient_mu_base: Array1<f64>,
    pub(crate) hessian_ml_base: Array1<f64>,
    pub(crate) hessian_mm_u: Array1<f64>,
    pub(crate) hessian_mm_v: Array1<f64>,
    pub(crate) hessian_mm_uv: Array1<f64>,
}

pub(crate) struct GlsWiggleFirstDirCoeffs {
    pub(crate) coeff_mm_base: Array1<f64>,
    pub(crate) coeff_ml_base: Array1<f64>,
    pub(crate) coeff_ll_base: Array1<f64>,
    pub(crate) coeff_mm_u: Array1<f64>,
    pub(crate) coeff_ml_u: Array1<f64>,
    pub(crate) coeff_ll_u: Array1<f64>,
    pub(crate) mean_wiggle_u: Array1<f64>,
    pub(crate) gradient_mu_u: Array1<f64>,
    pub(crate) scale_wiggle_u: Array1<f64>,
    pub(crate) mean_wiggle_base: Array1<f64>,
    pub(crate) gradient_mu_base: Array1<f64>,
    pub(crate) gradient_ls_base: Array1<f64>,
    pub(crate) gradient_ls_u: Array1<f64>,
    pub(crate) scale_wiggle_base: Array1<f64>,
    pub(crate) hessian_mm_base: Array1<f64>,
    pub(crate) hessian_mm_u: Array1<f64>,
}

pub(crate) fn gls_wiggle_first_directional_coeffs(
    rows: &GaussianJointRowScalars,
    geom: &GaussianLocationScaleWiggleGeometry,
    q_u: &Array1<f64>,
    zeta_u: &Array1<f64>,
    s1_u: &Array1<f64>,
    g2_u: &Array1<f64>,
) -> GlsWiggleFirstDirCoeffs {
    let tower = gaussian_row_first_tower(rows, q_u, zeta_u);
    let base = &tower.base;
    let first = &tower.first;
    let d = &geom.dq_dq0;
    let coeff_mm_base =
        &base.hessian_mm * &d.mapv(|value| value * value) + &base.gradient_mu * &geom.d2q_dq02;
    let coeff_ml_base = &base.hessian_ml * d;
    let coeff_ll_base = base.hessian_ll.clone();
    let coeff_mm_u = &first.hessian_mm * &d.mapv(|value| value * value)
        + &(2.0 * &base.hessian_mm * d * s1_u)
        + &(&first.gradient_mu * &geom.d2q_dq02)
        + &(&base.gradient_mu * g2_u);
    let coeff_ml_u = &first.hessian_ml * d + &base.hessian_ml * s1_u;
    let coeff_ll_u = first.hessian_ll.clone();
    let mean_wiggle_u = &first.hessian_mm * d + &base.hessian_mm * s1_u;
    let gradient_mu_u = first.gradient_mu.clone();
    let scale_wiggle_u = first.hessian_ml.clone();
    let mean_wiggle_base = &base.hessian_mm * d;
    GlsWiggleFirstDirCoeffs {
        coeff_mm_base,
        coeff_ml_base,
        coeff_ll_base,
        coeff_mm_u,
        coeff_ml_u,
        coeff_ll_u,
        mean_wiggle_u,
        gradient_mu_u,
        scale_wiggle_u,
        mean_wiggle_base,
        gradient_mu_base: base.gradient_mu.clone(),
        gradient_ls_base: base.gradient_ls.clone(),
        gradient_ls_u: first.gradient_ls.clone(),
        scale_wiggle_base: base.hessian_ml.clone(),
        hessian_mm_base: base.hessian_mm.clone(),
        hessian_mm_u: first.hessian_mm.clone(),
    }
}

/// The two probe directions resolved to row space for the GLS Wiggle joint
/// second directional derivative: `xi`/`zeta` are the X_mu/X_ls contractions,
/// and `q`/`s1`/`g2` are the mixed first/second-derivative wiggle pieces.
pub(crate) struct GlsWiggleDirPieces<'a> {
    pub(crate) zeta_u: &'a Array1<f64>,
    pub(crate) zeta_v: &'a Array1<f64>,
    pub(crate) zeta_uv: &'a Array1<f64>,
    pub(crate) q_u: &'a Array1<f64>,
    pub(crate) q_v: &'a Array1<f64>,
    pub(crate) q_uv: &'a Array1<f64>,
    pub(crate) s1_u: &'a Array1<f64>,
    pub(crate) s1_v: &'a Array1<f64>,
    pub(crate) s1_uv: &'a Array1<f64>,
    pub(crate) g2_u: &'a Array1<f64>,
    pub(crate) g2_v: &'a Array1<f64>,
    pub(crate) g2_uv: &'a Array1<f64>,
}

/// Compute the shared GLS Wiggle second-directional row coefficients from the
/// per-row scalars, wiggle geometry, and the resolved probe directions.
pub(crate) fn gls_wiggle_second_directional_coeffs(
    rows: &GaussianJointRowScalars,
    geom: &GaussianLocationScaleWiggleGeometry,
    dir: &GlsWiggleDirPieces<'_>,
) -> GlsWiggleSecondDirCoeffs {
    let GlsWiggleDirPieces {
        zeta_u,
        zeta_v,
        zeta_uv,
        q_u,
        q_v,
        q_uv,
        s1_u,
        s1_v,
        s1_uv,
        g2_u,
        g2_v,
        g2_uv,
    } = *dir;
    let tower = gaussian_row_second_tower(rows, q_u, zeta_u, q_v, zeta_v, q_uv, zeta_uv);
    let base = &tower.base;
    let first_u = &tower.first_a;
    let first_v = &tower.first_b;
    let second_uv = &tower.second;
    let d = &geom.dq_dq0;
    let d2 = &geom.d2q_dq02;
    let d_squared = d.mapv(|value| value * value);
    let objective_uv = &base.hessian_mm * &(q_u * q_v)
        + &base.hessian_ml * &(q_u * zeta_v + q_v * zeta_u)
        + &base.hessian_ll * &(zeta_u * zeta_v)
        + &base.gradient_mu * q_uv
        + &base.gradient_ls * zeta_uv;
    let coeff_mm_base = &base.hessian_mm * &d_squared + &base.gradient_mu * d2;
    let coeff_mm_u = &first_u.hessian_mm * &d_squared
        + &(2.0 * &base.hessian_mm * d * s1_u)
        + &(&first_u.gradient_mu * d2)
        + &(&base.gradient_mu * g2_u);
    let coeff_mm_v = &first_v.hessian_mm * &d_squared
        + &(2.0 * &base.hessian_mm * d * s1_v)
        + &(&first_v.gradient_mu * d2)
        + &(&base.gradient_mu * g2_v);
    let coeff_mm_uv = &(&second_uv.hessian_mm * &d_squared)
        + &(2.0 * &first_u.hessian_mm * d * s1_v)
        + &(2.0 * &first_v.hessian_mm * d * s1_u)
        + &(2.0 * &base.hessian_mm * s1_u * s1_v)
        + &(2.0 * &base.hessian_mm * d * s1_uv)
        + &(&second_uv.gradient_mu * d2)
        + &(&first_u.gradient_mu * g2_v)
        + &(&first_v.gradient_mu * g2_u)
        + &(&base.gradient_mu * g2_uv);
    let coeff_ml_base = &base.hessian_ml * d;
    let coeff_ml_u = &first_u.hessian_ml * d + &base.hessian_ml * s1_u;
    let coeff_ml_v = &first_v.hessian_ml * d + &base.hessian_ml * s1_v;
    let coeff_ml_uv = &(&second_uv.hessian_ml * d)
        + &(&first_u.hessian_ml * s1_v)
        + &(&first_v.hessian_ml * s1_u)
        + &(&base.hessian_ml * s1_uv);
    let coeff_ll_base = base.hessian_ll.clone();
    let coeff_ll_u = first_u.hessian_ll.clone();
    let coeff_ll_v = first_v.hessian_ll.clone();
    let coeff_ll_uv = second_uv.hessian_ll.clone();
    let mean_wiggle_base = &base.hessian_mm * d;
    let a_u = &first_u.hessian_mm * d + &base.hessian_mm * s1_u;
    let a_v = &first_v.hessian_mm * d + &base.hessian_mm * s1_v;
    let a_uv = &second_uv.hessian_mm * d
        + &first_u.hessian_mm * s1_v
        + &first_v.hessian_mm * s1_u
        + &base.hessian_mm * s1_uv;
    let c_u = first_u.gradient_mu.clone();
    let c_v = first_v.gradient_mu.clone();
    let c_uv = second_uv.gradient_mu.clone();
    let l_u = first_u.hessian_ml.clone();
    let l_v = first_v.hessian_ml.clone();
    let l_uv = second_uv.hessian_ml.clone();

    GlsWiggleSecondDirCoeffs {
        objective_uv,
        coeff_mm_base,
        coeff_mm_u,
        coeff_mm_v,
        coeff_mm_uv,
        coeff_ml_base,
        coeff_ml_u,
        coeff_ml_v,
        coeff_ml_uv,
        coeff_ll_base,
        coeff_ll_u,
        coeff_ll_v,
        coeff_ll_uv,
        mean_wiggle_base,
        a_u,
        a_v,
        a_uv,
        c_u,
        c_v,
        c_uv,
        gradient_ls_base: base.gradient_ls.clone(),
        gradient_ls_u: first_u.gradient_ls.clone(),
        gradient_ls_v: first_v.gradient_ls.clone(),
        gradient_ls_uv: second_uv.gradient_ls.clone(),
        l_u,
        l_v,
        l_uv,
        hessian_mm_base: base.hessian_mm.clone(),
        gradient_mu_base: base.gradient_mu.clone(),
        hessian_ml_base: base.hessian_ml.clone(),
        hessian_mm_u: first_u.hessian_mm.clone(),
        hessian_mm_v: first_v.hessian_mm.clone(),
        hessian_mm_uv: second_uv.hessian_mm.clone(),
    }
}

impl GaussianLocationScaleWiggleFamily {
    fn hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        let Some((xmu, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        Ok(Some(Arc::new(WiggleHessianWorkspace::<6, _>::new(
            self.clone(),
            block_states,
            specs,
            vec![xmu.into_owned(), x_ls.into_owned()],
            subsample,
        )?)))
    }

    pub(crate) fn exact_newton_joint_hessian_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: Option<&[ParameterBlockSpec]>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((xmu, x_ls)) = self.exact_joint_dense_block_designs(specs)? else {
            return Ok(None);
        };
        let rows = self.likelihood_rows(block_states, 0)?;
        let (_, hessian) = rows.gradient_hessian(&[&xmu, &x_ls])?;
        Ok(Some(hessian))
    }

    pub(crate) fn exact_newton_joint_hessian_directional_derivative_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: Option<&[ParameterBlockSpec]>,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((xmu, x_ls)) = self.exact_joint_dense_block_designs(specs)? else {
            return Ok(None);
        };
        self.likelihood_rows(block_states, 1)?
            .hessian_along(&[&xmu, &x_ls], d_beta_flat)
            .map(Some)
    }

    pub(crate) fn exact_newton_joint_hessian_second_directional_derivative_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: Option<&[ParameterBlockSpec]>,
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((xmu, x_ls)) = self.exact_joint_dense_block_designs(specs)? else {
            return Ok(None);
        };
        self.likelihood_rows(block_states, 2)?
            .hessian_along_both(&[&xmu, &x_ls], d_beta_u_flat, d_beta_v_flat)
            .map(Some)
    }

    pub(crate) fn exact_newton_joint_psi_terms_from_designs(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        xmu: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        let Some(dir_a) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_index,
            xmu,
            x_ls,
            &self.policy,
        )?
        else {
            return Ok(None);
        };
        let q0 = &block_states[Self::BLOCK_MU].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let betaw = &block_states[Self::BLOCK_WIGGLE].beta;
        let q = q0 + etaw;
        let geom = self.wiggle_geometry(q0.view(), betaw.view())?;
        let rows = self.get_or_compute_row_scalars(&q, eta_ls)?;
        let xmu_map = dir_a.x_primary_psi.as_linear_map_ref();
        let x_ls_map = dir_a.x_ls_psi.as_linear_map_ref();

        let q_a = &geom.dq_dq0 * &dir_a.z_primary_psi;
        let s1_a = &geom.d2q_dq02 * &dir_a.z_primary_psi;
        let g2_a = &geom.d3q_dq03 * &dir_a.z_primary_psi;
        let basis_a = scale_matrix_rows(&geom.basis_d1, &dir_a.z_primary_psi)?;
        let basis1_a = scale_matrix_rows(&geom.basis_d2, &dir_a.z_primary_psi)?;
        let e_a = &dir_a.z_ls_psi;
        // The generated Gaussian row tower owns every likelihood derivative.
        // This function only pulls those neutral `(q, eta_ls)` channels back
        // through the nonlinear wiggle geometry and the design maps.
        let GlsWiggleFirstDirCoeffs {
            coeff_mm_base: coeff_mm,
            coeff_ml_base: coeff_ml,
            coeff_ll_base: coeff_ll,
            coeff_mm_u: coeff_mm_a,
            coeff_ml_u: coeff_ml_a,
            coeff_ll_u: coeff_ll_a,
            mean_wiggle_u: a_a,
            gradient_mu_u: c_a,
            scale_wiggle_u: l_a,
            mean_wiggle_base: a,
            gradient_mu_base: c,
            gradient_ls_base: s_ls,
            gradient_ls_u: s_ls_a,
            scale_wiggle_base: l,
            hessian_mm_base,
            hessian_mm_u,
        } = gls_wiggle_first_directional_coeffs(&rows, &geom, &q_a, e_a, &s1_a, &g2_a);
        let s_mu = &c * &geom.dq_dq0;
        let s_mu_a = &c_a * &geom.dq_dq0 + &c * &s1_a;

        let objective_psi = (&c * &q_a + &s_ls * e_a).sum();
        let score_psi = gaussian_pack_wiggle_joint_score(
            &(xmu_map.transpose_mul(s_mu.view()) + fast_atv(xmu, &s_mu_a)),
            &(x_ls_map.transpose_mul(s_ls.view()) + fast_atv(x_ls, &s_ls_a)),
            &(fast_atv(&basis_a, &c) + fast_atv(&geom.basis, &c_a)),
        );
        let h_mm_a1 = weighted_crossprod_psi_maps(
            xmu_map,
            coeff_mm.view(),
            CustomFamilyPsiLinearMapRef::Dense(xmu),
        ).map_err(|error| error.to_string())?;
        let h_mm = &h_mm_a1 + &h_mm_a1.t() + &xt_diag_x_dense(xmu, &coeff_mm_a)?;
        let h_ml = weighted_crossprod_psi_maps(
            xmu_map,
            coeff_ml.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            CustomFamilyPsiLinearMapRef::Dense(xmu),
            coeff_ml.view(),
            x_ls_map,
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(xmu, &coeff_ml_a, x_ls)?;
        let h_ll_a1 = weighted_crossprod_psi_maps(
            x_ls_map,
            coeff_ll.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())?;
        let h_ll = &h_ll_a1 + &h_ll_a1.t() + &xt_diag_x_dense(x_ls, &coeff_ll_a)?;
        let h_mw = weighted_crossprod_psi_maps(
            xmu_map,
            a.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(xmu, &a_a, &geom.basis)?
            + &xt_diag_y_dense(xmu, &a, &basis_a)?
            + &weighted_crossprod_psi_maps(
                xmu_map,
                c.view(),
                CustomFamilyPsiLinearMapRef::Dense(&geom.basis_d1),
            ).map_err(|error| error.to_string())?
            + &xt_diag_y_dense(xmu, &c_a, &geom.basis_d1)?
            + &xt_diag_y_dense(xmu, &c, &basis1_a)?;
        let h_lw = weighted_crossprod_psi_maps(
            x_ls_map,
            l.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(x_ls, &l_a, &geom.basis)?
            + &xt_diag_y_dense(x_ls, &l, &basis_a)?;
        let h_ww_a1 = xt_diag_y_dense(&basis_a, &hessian_mm_base, &geom.basis)?;
        let h_ww = &h_ww_a1 + &h_ww_a1.t() + &xt_diag_x_dense(&geom.basis, &hessian_mm_u)?;

        Ok(Some(gam_problem::ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi: gaussian_pack_wiggle_joint_symmetrichessian(
                &h_mm, &h_ml, &h_mw, &h_ll, &h_lw, &h_ww,
            ),
            hessian_psi_operator: None,
        }))
    }

    pub(crate) fn exact_newton_joint_psisecond_order_terms_from_designs(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
        xmu: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        let Some(dir_a) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_i,
            xmu,
            x_ls,
            &self.policy,
        )?
        else {
            return Ok(None);
        };
        let Some(dir_b) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_j,
            xmu,
            x_ls,
            &self.policy,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(
            self.exact_newton_joint_psisecond_order_terms_from_parts(
                block_states,
                derivative_blocks,
                &dir_a,
                &dir_b,
                xmu,
                x_ls,
            )?,
        ))
    }

    pub(crate) fn exact_newton_joint_psisecond_order_terms_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        dir_a: &LocationScaleJointPsiDirection,
        dir_b: &LocationScaleJointPsiDirection,
        xmu: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<gam_problem::ExactNewtonJointPsiSecondOrderTerms, String> {
        let second_drifts = self.exact_newton_joint_psisecond_design_drifts(
            block_states,
            derivative_blocks,
            dir_a,
            dir_b,
            xmu,
            x_ls,
        )?;
        let n = self.y.len();
        let xmu_a_map = dir_a.x_primary_psi.as_linear_map_ref();
        let x_ls_a_map = dir_a.x_ls_psi.as_linear_map_ref();
        let xmu_b_map = dir_b.x_primary_psi.as_linear_map_ref();
        let x_ls_b_map = dir_b.x_ls_psi.as_linear_map_ref();
        let xmu_ab_map = second_psi_linear_map(
            second_drifts.x_primary_ab_action.as_ref(),
            second_drifts.x_primary_ab.as_ref(),
            n,
            xmu.ncols(),
        );
        let x_ls_ab_map = second_psi_linear_map(
            second_drifts.x_ls_ab_action.as_ref(),
            second_drifts.x_ls_ab.as_ref(),
            n,
            x_ls.ncols(),
        );
        let q0 = &block_states[Self::BLOCK_MU].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let betaw = &block_states[Self::BLOCK_WIGGLE].beta;
        let q = q0 + etaw;
        let geom = self.wiggle_geometry(q0.view(), betaw.view())?;
        let rows = self.get_or_compute_row_scalars(&q, eta_ls)?;

        let q_a = &geom.dq_dq0 * &dir_a.z_primary_psi;
        let q_b = &geom.dq_dq0 * &dir_b.z_primary_psi;
        let q_ab = &(&geom.dq_dq0 * &second_drifts.z_primary_ab)
            + &(&geom.d2q_dq02 * &(&dir_a.z_primary_psi * &dir_b.z_primary_psi));
        let s1_a = &geom.d2q_dq02 * &dir_a.z_primary_psi;
        let s1_b = &geom.d2q_dq02 * &dir_b.z_primary_psi;
        let s1_ab = &(&geom.d3q_dq03 * &(&dir_a.z_primary_psi * &dir_b.z_primary_psi))
            + &(&geom.d2q_dq02 * &second_drifts.z_primary_ab);
        let g2_a = &geom.d3q_dq03 * &dir_a.z_primary_psi;
        let g2_b = &geom.d3q_dq03 * &dir_b.z_primary_psi;
        let g2_ab = &(&geom.d4q_dq04 * &(&dir_a.z_primary_psi * &dir_b.z_primary_psi))
            + &(&geom.d3q_dq03 * &second_drifts.z_primary_ab);
        let basis_a = scale_matrix_rows(&geom.basis_d1, &dir_a.z_primary_psi)?;
        let basis_b = scale_matrix_rows(&geom.basis_d1, &dir_b.z_primary_psi)?;
        let basis_ab = scale_matrix_rows(&geom.basis_d1, &second_drifts.z_primary_ab)?
            + &scale_matrix_rows(
                &geom.basis_d2,
                &(&dir_a.z_primary_psi * &dir_b.z_primary_psi),
            )?;
        let basis1_a = scale_matrix_rows(&geom.basis_d2, &dir_a.z_primary_psi)?;
        let basis1_b = scale_matrix_rows(&geom.basis_d2, &dir_b.z_primary_psi)?;
        let basis1_ab = scale_matrix_rows(&geom.basis_d2, &second_drifts.z_primary_ab)?
            + &scale_matrix_rows(
                &geom.basis_d3,
                &(&dir_a.z_primary_psi * &dir_b.z_primary_psi),
            )?;

        let e_a = &dir_a.z_ls_psi;
        let e_b = &dir_b.z_ls_psi;
        let e_ab = &second_drifts.z_ls_ab;
        let GlsWiggleSecondDirCoeffs {
            objective_uv,
            coeff_mm_base: coeff_mm,
            coeff_mm_u: coeff_mm_a,
            coeff_mm_v: coeff_mm_b,
            coeff_mm_uv: coeff_mm_ab,
            coeff_ml_base: coeff_ml,
            coeff_ml_u: coeff_ml_a,
            coeff_ml_v: coeff_ml_b,
            coeff_ml_uv: coeff_ml_ab,
            coeff_ll_base: coeff_ll,
            coeff_ll_u: coeff_ll_a,
            coeff_ll_v: coeff_ll_b,
            coeff_ll_uv: coeff_ll_ab,
            mean_wiggle_base: a,
            a_u: a_a,
            a_v: a_b,
            a_uv: a_ab,
            gradient_mu_base: c,
            c_u: c_a,
            c_v: c_b,
            c_uv: c_ab,
            gradient_ls_base: s_ls,
            gradient_ls_u: s_ls_a,
            gradient_ls_v: s_ls_b,
            gradient_ls_uv: s_ls_ab,
            hessian_ml_base: l,
            l_u: l_a,
            l_v: l_b,
            l_uv: l_ab,
            hessian_mm_base,
            hessian_mm_u: hessian_mm_a,
            hessian_mm_v: hessian_mm_b,
            hessian_mm_uv: hessian_mm_ab,
        } = gls_wiggle_second_directional_coeffs(
            &rows,
            &geom,
            &GlsWiggleDirPieces {
                zeta_u: e_a,
                zeta_v: e_b,
                zeta_uv: e_ab,
                q_u: &q_a,
                q_v: &q_b,
                q_uv: &q_ab,
                s1_u: &s1_a,
                s1_v: &s1_b,
                s1_uv: &s1_ab,
                g2_u: &g2_a,
                g2_v: &g2_b,
                g2_uv: &g2_ab,
            },
        );
        let s_mu = &c * &geom.dq_dq0;
        let s_mu_a = &c_a * &geom.dq_dq0 + &c * &s1_a;
        let s_mu_b = &c_b * &geom.dq_dq0 + &c * &s1_b;
        let s_mu_ab = &c_ab * &geom.dq_dq0 + &c_a * &s1_b + &c_b * &s1_a + &c * &s1_ab;

        let objective_psi_psi = objective_uv.sum();

        let score_psi_psi = gaussian_pack_wiggle_joint_score(
            &(xmu_ab_map.transpose_mul(s_mu.view())
                + xmu_a_map.transpose_mul(s_mu_b.view())
                + xmu_b_map.transpose_mul(s_mu_a.view())
                + fast_atv(xmu, &s_mu_ab)),
            &(x_ls_ab_map.transpose_mul(s_ls.view())
                + x_ls_a_map.transpose_mul(s_ls_b.view())
                + x_ls_b_map.transpose_mul(s_ls_a.view())
                + fast_atv(x_ls, &s_ls_ab)),
            &(fast_atv(&basis_ab, &c)
                + fast_atv(&basis_a, &c_b)
                + fast_atv(&basis_b, &c_a)
                + fast_atv(&geom.basis, &c_ab)),
        );

        let hmm_ab = weighted_crossprod_psi_maps(
            xmu_ab_map,
            coeff_mm.view(),
            CustomFamilyPsiLinearMapRef::Dense(xmu),
        ).map_err(|error| error.to_string())?;
        let hmm_ij = weighted_crossprod_psi_maps(xmu_a_map, coeff_mm.view(), xmu_b_map).map_err(|error| error.to_string())?;
        let hmm_iwj = weighted_crossprod_psi_maps(
            xmu_a_map,
            coeff_mm_b.view(),
            CustomFamilyPsiLinearMapRef::Dense(xmu),
        ).map_err(|error| error.to_string())?;
        let hmm_jwi = weighted_crossprod_psi_maps(
            xmu_b_map,
            coeff_mm_a.view(),
            CustomFamilyPsiLinearMapRef::Dense(xmu),
        ).map_err(|error| error.to_string())?;
        let h_mm = &hmm_ab
            + &hmm_ab.t()
            + &hmm_ij
            + hmm_ij.t()
            + &hmm_iwj
            + hmm_iwj.t()
            + &hmm_jwi
            + hmm_jwi.t()
            + &xt_diag_x_dense(xmu, &coeff_mm_ab)?;
        let h_ml = weighted_crossprod_psi_maps(
            xmu_ab_map,
            coeff_ml.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(xmu_a_map, coeff_ml.view(), x_ls_b_map).map_err(|error| error.to_string())?
            + &weighted_crossprod_psi_maps(xmu_b_map, coeff_ml.view(), x_ls_a_map).map_err(|error| error.to_string())?
            + &weighted_crossprod_psi_maps(
                xmu_a_map,
                coeff_ml_b.view(),
                CustomFamilyPsiLinearMapRef::Dense(x_ls),
            ).map_err(|error| error.to_string())?
            + &weighted_crossprod_psi_maps(
                xmu_b_map,
                coeff_ml_a.view(),
                CustomFamilyPsiLinearMapRef::Dense(x_ls),
            ).map_err(|error| error.to_string())?
            + &weighted_crossprod_psi_maps(
                CustomFamilyPsiLinearMapRef::Dense(xmu),
                coeff_ml_a.view(),
                x_ls_b_map,
            ).map_err(|error| error.to_string())?
            + &weighted_crossprod_psi_maps(
                CustomFamilyPsiLinearMapRef::Dense(xmu),
                coeff_ml_b.view(),
                x_ls_a_map,
            ).map_err(|error| error.to_string())?
            + &xt_diag_y_dense(xmu, &coeff_ml_ab, x_ls)?
            + &weighted_crossprod_psi_maps(
                CustomFamilyPsiLinearMapRef::Dense(xmu),
                coeff_ml.view(),
                x_ls_ab_map,
            ).map_err(|error| error.to_string())?;
        let hll_ab = weighted_crossprod_psi_maps(
            x_ls_ab_map,
            coeff_ll.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())?;
        let hll_ij = weighted_crossprod_psi_maps(x_ls_a_map, coeff_ll.view(), x_ls_b_map).map_err(|error| error.to_string())?;
        let hll_iwj = weighted_crossprod_psi_maps(
            x_ls_a_map,
            coeff_ll_b.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())?;
        let hll_jwi = weighted_crossprod_psi_maps(
            x_ls_b_map,
            coeff_ll_a.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())?;
        let h_ll = &hll_ab
            + &hll_ab.t()
            + &hll_ij
            + hll_ij.t()
            + &hll_iwj
            + hll_iwj.t()
            + &hll_jwi
            + hll_jwi.t()
            + &xt_diag_x_dense(x_ls, &coeff_ll_ab)?;
        let h_mw = weighted_crossprod_psi_maps(
            xmu_ab_map,
            a.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            xmu_a_map,
            a_b.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            xmu_a_map,
            a.view(),
            CustomFamilyPsiLinearMapRef::Dense(&basis_b),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            xmu_b_map,
            a_a.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(xmu, &a_ab, &geom.basis)?
            + &xt_diag_y_dense(xmu, &a_a, &basis_b)?
            + &weighted_crossprod_psi_maps(
                xmu_b_map,
                a.view(),
                CustomFamilyPsiLinearMapRef::Dense(&basis_a),
            ).map_err(|error| error.to_string())?
            + &xt_diag_y_dense(xmu, &a_b, &basis_a)?
            + &xt_diag_y_dense(xmu, &a, &basis_ab)?
            + &weighted_crossprod_psi_maps(
                xmu_ab_map,
                c.view(),
                CustomFamilyPsiLinearMapRef::Dense(&geom.basis_d1),
            ).map_err(|error| error.to_string())?
            + &weighted_crossprod_psi_maps(
                xmu_a_map,
                c_b.view(),
                CustomFamilyPsiLinearMapRef::Dense(&geom.basis_d1),
            ).map_err(|error| error.to_string())?
            + &weighted_crossprod_psi_maps(
                xmu_a_map,
                c.view(),
                CustomFamilyPsiLinearMapRef::Dense(&basis1_b),
            ).map_err(|error| error.to_string())?
            + &weighted_crossprod_psi_maps(
                xmu_b_map,
                c_a.view(),
                CustomFamilyPsiLinearMapRef::Dense(&geom.basis_d1),
            ).map_err(|error| error.to_string())?
            + &xt_diag_y_dense(xmu, &c_ab, &geom.basis_d1)?
            + &xt_diag_y_dense(xmu, &c_a, &basis1_b)?
            + &weighted_crossprod_psi_maps(
                xmu_b_map,
                c.view(),
                CustomFamilyPsiLinearMapRef::Dense(&basis1_a),
            ).map_err(|error| error.to_string())?
            + &xt_diag_y_dense(xmu, &c_b, &basis1_a)?
            + &xt_diag_y_dense(xmu, &c, &basis1_ab)?;
        let h_lw = weighted_crossprod_psi_maps(
            x_ls_ab_map,
            l.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            x_ls_a_map,
            l_b.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            x_ls_a_map,
            l.view(),
            CustomFamilyPsiLinearMapRef::Dense(&basis_b),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            x_ls_b_map,
            l_a.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(x_ls, &l_ab, &geom.basis)?
            + &xt_diag_y_dense(x_ls, &l_a, &basis_b)?
            + &weighted_crossprod_psi_maps(
                x_ls_b_map,
                l.view(),
                CustomFamilyPsiLinearMapRef::Dense(&basis_a),
            ).map_err(|error| error.to_string())?
            + &xt_diag_y_dense(x_ls, &l_b, &basis_a)?
            + &xt_diag_y_dense(x_ls, &l, &basis_ab)?;
        let hww_ab = xt_diag_y_dense(&basis_ab, &hessian_mm_base, &geom.basis)?;
        let hww_ij = xt_diag_y_dense(&basis_a, &hessian_mm_base, &basis_b)?;
        let hww_iwj = xt_diag_y_dense(&basis_a, &hessian_mm_b, &geom.basis)?;
        let hww_jwi = xt_diag_y_dense(&basis_b, &hessian_mm_a, &geom.basis)?;
        let h_ww = &hww_ab
            + &hww_ab.t()
            + &hww_ij
            + hww_ij.t()
            + &hww_iwj
            + hww_iwj.t()
            + &hww_jwi
            + hww_jwi.t()
            + &xt_diag_x_dense(&geom.basis, &hessian_mm_ab)?;

        Ok(gam_problem::ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi,
            score_psi_psi,
            hessian_psi_psi: gaussian_pack_wiggle_joint_symmetrichessian(
                &h_mm, &h_ml, &h_mw, &h_ll, &h_lw, &h_ww,
            ),
            hessian_psi_psi_operator: None,
        })
    }

    pub(crate) fn exact_newton_joint_psihessian_directional_derivative_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        dir_a: &LocationScaleJointPsiDirection,
        d_beta_flat: &Array1<f64>,
        xmu: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let pmu = xmu.ncols();
        let p_ls = x_ls.ncols();
        let xmu_map = dir_a.x_primary_psi.as_linear_map_ref();
        let x_ls_map = dir_a.x_ls_psi.as_linear_map_ref();
        let q0 = &block_states[Self::BLOCK_MU].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let betaw = &block_states[Self::BLOCK_WIGGLE].beta;
        let layout = GamlssBetaLayout::withwiggle(pmu, p_ls, betaw.len());
        let (umu, u_ls, uw) = layout.split_three(
            d_beta_flat,
            "GaussianLocationScaleWiggleFamily joint psi hessian directional derivative",
        )?;
        let q = q0 + etaw;
        let geom = self.wiggle_geometry(q0.view(), betaw.view())?;
        let rows = self.get_or_compute_row_scalars(&q, eta_ls)?;

        let xi = fast_av(xmu, &umu);
        let zeta = fast_av(x_ls, &u_ls);
        let zmu_a_u = xmu_map.forward_mul(umu.view());
        let zls_a_u = x_ls_map.forward_mul(u_ls.view());
        let b1u = fast_av(&geom.basis_d1, &uw);
        let b2u = fast_av(&geom.basis_d2, &uw);
        let b3u = fast_av(&geom.basis_d3, &uw);

        let q_u = &(&geom.dq_dq0 * &xi) + &fast_av(&geom.basis, &uw);
        let s1_u = &(&geom.d2q_dq02 * &xi) + &b1u;
        let g2_u = &(&geom.d3q_dq03 * &xi) + &b2u;
        let g3_u = &(&geom.d4q_dq04 * &xi) + &b3u;

        let q_a = &geom.dq_dq0 * &dir_a.z_primary_psi;
        let s1_a = &geom.d2q_dq02 * &dir_a.z_primary_psi;
        let g2_a = &geom.d3q_dq03 * &dir_a.z_primary_psi;
        let q_a_u = &(&s1_u * &dir_a.z_primary_psi) + &(&geom.dq_dq0 * &zmu_a_u);
        let s1_a_u = &(&g2_u * &dir_a.z_primary_psi) + &(&geom.d2q_dq02 * &zmu_a_u);
        let g2_a_u = &(&g3_u * &dir_a.z_primary_psi) + &(&geom.d3q_dq03 * &zmu_a_u);

        let basis_u = scale_matrix_rows(&geom.basis_d1, &xi)?;
        let basis1_u = scale_matrix_rows(&geom.basis_d2, &xi)?;
        let basis_a = scale_matrix_rows(&geom.basis_d1, &dir_a.z_primary_psi)?;
        let basis1_a = scale_matrix_rows(&geom.basis_d2, &dir_a.z_primary_psi)?;
        let basis_a_u = scale_matrix_rows(&geom.basis_d2, &(&xi * &dir_a.z_primary_psi))?
            + &scale_matrix_rows(&geom.basis_d1, &zmu_a_u)?;
        let basis1_a_u = scale_matrix_rows(&geom.basis_d3, &(&xi * &dir_a.z_primary_psi))?
            + &scale_matrix_rows(&geom.basis_d2, &zmu_a_u)?;

        let e_a = &dir_a.z_ls_psi;
        let GlsWiggleSecondDirCoeffs {
            coeff_mm_u,
            coeff_mm_uv: coeff_mm_a_u,
            coeff_ml_u,
            coeff_ml_uv: coeff_ml_a_u,
            coeff_ll_u,
            coeff_ll_uv: coeff_ll_a_u,
            mean_wiggle_base: a,
            a_u,
            a_v: a_a,
            a_uv: a_a_u,
            gradient_mu_base: c,
            c_u,
            c_v: c_a,
            c_uv: c_a_u,
            hessian_ml_base: l,
            l_u,
            l_v: l_a,
            l_uv: l_a_u,
            hessian_mm_base,
            hessian_mm_u,
            hessian_mm_uv: hessian_mm_a_u,
            ..
        } = gls_wiggle_second_directional_coeffs(
            &rows,
            &geom,
            &GlsWiggleDirPieces {
                zeta_u: &zeta,
                zeta_v: e_a,
                zeta_uv: &zls_a_u,
                q_u: &q_u,
                q_v: &q_a,
                q_uv: &q_a_u,
                s1_u: &s1_u,
                s1_v: &s1_a,
                s1_uv: &s1_a_u,
                g2_u: &g2_u,
                g2_v: &g2_a,
                g2_uv: &g2_a_u,
            },
        );

        let hmm_a1 = weighted_crossprod_psi_maps(
            xmu_map,
            coeff_mm_u.view(),
            CustomFamilyPsiLinearMapRef::Dense(xmu),
        ).map_err(|error| error.to_string())?;
        let h_mm = &hmm_a1 + &hmm_a1.t() + &xt_diag_x_dense(xmu, &coeff_mm_a_u)?;
        let h_ml = weighted_crossprod_psi_maps(
            xmu_map,
            coeff_ml_u.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            CustomFamilyPsiLinearMapRef::Dense(xmu),
            coeff_ml_u.view(),
            x_ls_map,
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(xmu, &coeff_ml_a_u, x_ls)?;
        let hll_a1 = weighted_crossprod_psi_maps(
            x_ls_map,
            coeff_ll_u.view(),
            CustomFamilyPsiLinearMapRef::Dense(x_ls),
        ).map_err(|error| error.to_string())?;
        let h_ll = &hll_a1 + &hll_a1.t() + &xt_diag_x_dense(x_ls, &coeff_ll_a_u)?;
        let h_mw = weighted_crossprod_psi_maps(
            xmu_map,
            a_u.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            xmu_map,
            a.view(),
            CustomFamilyPsiLinearMapRef::Dense(&basis_u),
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(xmu, &a_a_u, &geom.basis)?
            + &xt_diag_y_dense(xmu, &a_a, &basis_u)?
            + &xt_diag_y_dense(xmu, &a_u, &basis_a)?
            + &xt_diag_y_dense(xmu, &a, &basis_a_u)?
            + &weighted_crossprod_psi_maps(
                xmu_map,
                c_u.view(),
                CustomFamilyPsiLinearMapRef::Dense(&geom.basis_d1),
            ).map_err(|error| error.to_string())?
            + &weighted_crossprod_psi_maps(
                xmu_map,
                c.view(),
                CustomFamilyPsiLinearMapRef::Dense(&basis1_u),
            ).map_err(|error| error.to_string())?
            + &xt_diag_y_dense(xmu, &c_a_u, &geom.basis_d1)?
            + &xt_diag_y_dense(xmu, &c_a, &basis1_u)?
            + &xt_diag_y_dense(xmu, &c_u, &basis1_a)?
            + &xt_diag_y_dense(xmu, &c, &basis1_a_u)?;
        let h_lw = weighted_crossprod_psi_maps(
            x_ls_map,
            l_u.view(),
            CustomFamilyPsiLinearMapRef::Dense(&geom.basis),
        ).map_err(|error| error.to_string())? + &weighted_crossprod_psi_maps(
            x_ls_map,
            l.view(),
            CustomFamilyPsiLinearMapRef::Dense(&basis_u),
        ).map_err(|error| error.to_string())? + &xt_diag_y_dense(x_ls, &l_a_u, &geom.basis)?
            + &xt_diag_y_dense(x_ls, &l_a, &basis_u)?
            + &xt_diag_y_dense(x_ls, &l_u, &basis_a)?
            + &xt_diag_y_dense(x_ls, &l, &basis_a_u)?;
        let hww_a_u = xt_diag_y_dense(&basis_a_u, &hessian_mm_base, &geom.basis)?;
        let hww_aw = xt_diag_y_dense(&basis_a, &hessian_mm_u, &geom.basis)?;
        let hww_au = xt_diag_y_dense(&basis_a, &hessian_mm_base, &basis_u)?;
        let h_ww = &hww_a_u
            + &hww_a_u.t()
            + &hww_aw
            + hww_aw.t()
            + &hww_au
            + hww_au.t()
            + &xt_diag_x_dense(&geom.basis, &hessian_mm_a_u)?;

        Ok(gaussian_pack_wiggle_joint_symmetrichessian(
            &h_mm, &h_ml, &h_mw, &h_ll, &h_lw, &h_ww,
        ))
    }

    pub(crate) fn exact_newton_joint_psi_terms_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        let Some((xmu, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        self.exact_newton_joint_psi_terms_from_designs(
            block_states,
            derivative_blocks,
            psi_index,
            &xmu,
            &x_ls,
        )
    }

    pub(crate) fn exact_newton_joint_psisecond_order_terms_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        let Some((xmu, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        self.exact_newton_joint_psisecond_order_terms_from_designs(
            block_states,
            derivative_blocks,
            psi_i,
            psi_j,
            &xmu,
            &x_ls,
        )
    }

}

impl CustomFamily for GaussianLocationScaleWiggleFamily {
    // The self-limiting Jeffreys/Firth curvature bounds a coefficient the data do
    // not, but it is armed only when the unarmed fit proves it is needed (#979).
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        let state = block_states.get(block_idx).ok_or_else(|| {
            format!(
                "GaussianLocationScaleWiggleFamily block constraints: block {block_idx} is out of \
                 range for {} blocks",
                block_states.len()
            )
        })?;
        if state.beta.len() != spec.design.ncols() {
            return Err(format!(
                "GaussianLocationScaleWiggleFamily block constraints: block {block_idx} carries {} \
                 coefficients but its design has {} columns",
                state.beta.len(),
                spec.design.ncols()
            ));
        }
        if block_idx != Self::BLOCK_WIGGLE {
            return Ok(None);
        }
        Ok(monotone_wiggle_nonnegative_constraints(spec.design.ncols()))
    }

    fn post_update_block_beta(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
        beta: Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        assert!(!block_spec.name.is_empty());
        let state = block_states.get(block_idx).ok_or_else(|| {
            format!(
                "GaussianLocationScaleWiggleFamily post-update: block {block_idx} is out of range \
                 for {} blocks",
                block_states.len()
            )
        })?;
        if state.beta.len() != beta.len() {
            return Err(format!(
                "GaussianLocationScaleWiggleFamily post-update: block {block_idx} was updated from \
                 {} coefficients to {}",
                state.beta.len(),
                beta.len()
            ));
        }
        if block_idx != Self::BLOCK_WIGGLE {
            return Ok(beta);
        }
        let beta = project_monotone_wiggle_beta_nonnegative(beta);
        validate_monotone_wiggle_beta_nonnegative(
            &beta,
            "GaussianLocationScaleWiggleFamily post-update",
        )?;
        Ok(beta)
    }

    /// `Σ wᵢ (yᵢ − (η_μ,ᵢ + η_w,ᵢ))²`: the mean is the wiggled predictor, and the
    /// deviance is the same weighted RSS the un-wiggled family reports (#2786).
    fn classical_deviance(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<f64>, String> {
        validate_block_count::<GamlssError>(
            "GaussianLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        let eta_mu = &block_states[Self::BLOCK_MU].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let n = self.y.len();
        if eta_mu.len() != n || etaw.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "GaussianLocationScaleWiggleFamily deviance input size mismatch".to_string(),
            }
            .into());
        }
        super::location_scale::gaussian_weighted_rss(&self.y, &self.weights, |i| {
            eta_mu[i] + etaw[i]
        })
        .map(Some)
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        validate_block_count::<GamlssError>(
            "GaussianLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        let n = self.y.len();
        let eta_mu = &block_states[Self::BLOCK_MU].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        if eta_mu.len() != n || eta_ls.len() != n || etaw.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "GaussianLocationScaleWiggleFamily input size mismatch".to_string(),
            }
            .into());
        }
        let ln2pi = (2.0 * std::f64::consts::PI).ln();
        let certified: Vec<Result<(GaussianDiagonalRowKernel, f64, f64), String>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let q = eta_mu[i] + etaw[i];
                if !q.is_finite() {
                    return Err(GamlssError::row_geometry_unrepresentable(i, "Gaussian mean-plus-wiggle predictor", eta_mu[i], q));
                }
                // A zero-weight row must be inert in the response channel too,
                // not only in its weight. Substituting the row's own predictor
                // `q = eta_mu + etaw` for `y` does that for BOTH split channels
                // at once: `q - etaw = eta_mu` and `q - eta_mu = etaw`, i.e.
                // each block's working response collapses to that block's own
                // eta, which is exactly the neutralization
                // `log_sigma_working_response` applies in the row kernel. Rows
                // with positive weight are bit-unchanged.
                let response = if self.weights[i] == 0.0 { q } else { self.y[i] };
                let z_mu = response - etaw[i];
                let z_wiggle = response - eta_mu[i];
                if !z_mu.is_finite() || !z_wiggle.is_finite() {
                    return Err(GamlssError::row_geometry_unrepresentable(i, "Gaussian wiggle working response", q, if z_mu.is_finite() { z_wiggle } else { z_mu }));
                }
                Ok((
                    gaussian_diagonal_row_kernel(
                        i,
                        self.y[i],
                        q,
                        eta_ls[i],
                        self.weights[i],
                        self.sigma_floor,
                        ln2pi,
                    )?,
                    z_mu,
                    z_wiggle,
                ))
            })
            .collect();
        let mut rows = Vec::with_capacity(n);
        for row in certified {
            rows.push(row?);
        }
        let mut ll = 0.0;
        for (i, row) in rows.iter().enumerate() {
            ll += row.0.log_likelihood;
            if !ll.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "Gaussian wiggle cumulative log likelihood", eta_ls[i], ll));
            }
        }
        let zmu = Array1::from_iter(rows.iter().map(|row| row.1));
        let zw = Array1::from_iter(rows.iter().map(|row| row.2));
        let wmu = Array1::from_iter(rows.iter().map(|row| row.0.location_working_weight));
        let ww = wmu.clone();
        let zls = Array1::from_iter(rows.iter().map(|row| row.0.log_sigma_working_response));
        let wls = Array1::from_iter(rows.iter().map(|row| row.0.log_sigma_working_weight));

        Ok(FamilyEvaluation {
            log_likelihood: ll,
            blockworking_sets: vec![
                BlockWorkingSet::diagonal_checked(zmu, wmu)?,
                BlockWorkingSet::diagonal_checked(zls, wls)?,
                BlockWorkingSet::diagonal_checked(zw, ww)?,
            ],
        })
    }

    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        validate_block_count::<GamlssError>(
            "GaussianLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        let eta_mu = &block_states[Self::BLOCK_MU].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        if eta_mu.len() != self.y.len()
            || eta_ls.len() != self.y.len()
            || etaw.len() != self.y.len()
            || self.weights.len() != self.y.len()
        {
            return Err(GamlssError::DimensionMismatch {
                reason: "GaussianLocationScaleWiggleFamily input size mismatch".to_string(),
            }
            .into());
        }
        let ln2pi = (2.0 * std::f64::consts::PI).ln();
        let mut ll = 0.0;
        for i in 0..self.y.len() {
            let q = eta_mu[i] + etaw[i];
            ll += gaussian_diagonal_row_kernel(i, self.y[i], q, eta_ls[i], self.weights[i], self.sigma_floor, ln2pi)?
                .log_likelihood;
            if !ll.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "Gaussian wiggle cumulative log likelihood", eta_ls[i], ll));
            }
        }
        Ok(ll)
    }

    /// Outer-only log-likelihood with optional row subsample.
    ///
    /// When `options.outer_score_subsample` is `Some`, only the sampled rows
    /// contribute; each row's per-row log-likelihood term is multiplied by
    /// `WeightedOuterRow.weight`, the Horvitz–Thompson inverse-inclusion
    /// factor 1/π_i (uniform or stratified sampling both supported), so the
    /// partial sum is an unbiased estimator of the full-data log-likelihood.
    /// When `None`, this returns the full-data `log_likelihood_only`. Inner
    /// PIRLS line searches never install the subsample option, so they
    /// continue to score the exact full-data log-likelihood.
    fn log_likelihood_only_with_options(
        &self,
        block_states: &[ParameterBlockState],
        options: &BlockwiseFitOptions,
    ) -> Result<f64, String> {
        let Some(subsample) = options.outer_score_subsample.as_ref() else {
            return self.log_likelihood_only(block_states);
        };
        validate_block_count::<GamlssError>(
            "GaussianLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        let n = self.y.len();
        let eta_mu = &block_states[Self::BLOCK_MU].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        if eta_mu.len() != n || eta_ls.len() != n || etaw.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "GaussianLocationScaleWiggleFamily input size mismatch".to_string(),
            }
            .into());
        }
        let ln2pi = (2.0 * std::f64::consts::PI).ln();
        let mut ll = 0.0;
        for sampled in subsample.rows.iter() {
            let i = sampled.index;
            let q = eta_mu[i] + etaw[i];
            let row_ll =
                gaussian_diagonal_row_kernel(i, self.y[i], q, eta_ls[i], self.weights[i], self.sigma_floor, ln2pi)?
                    .log_likelihood;
            let contribution = scaled_signed_product3(sampled.weight, row_ll, 1.0);
            ll += contribution;
            if !contribution.is_finite() || !ll.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "Gaussian wiggle subsampled log likelihood", eta_ls[i], if contribution.is_finite() {
                        ll
                    } else {
                        contribution
                    }));
            }
        }
        Ok(ll)
    }

    fn requires_joint_outer_hyper_path(&self) -> bool {
        true
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        d_beta: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        validate_block_count::<GamlssError>(
            "GaussianLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        let pmu = self
            .mu_design
            .as_ref()
            .ok_or_else(|| {
                "GaussianLocationScaleWiggleFamily exact path is missing mu design".to_string()
            })?
            .ncols();
        let p_ls = self
            .log_sigma_design
            .as_ref()
            .ok_or_else(|| {
                "GaussianLocationScaleWiggleFamily exact path is missing log-sigma design"
                    .to_string()
            })?
            .ncols();
        let pw = block_states[Self::BLOCK_WIGGLE].beta.len();
        let total = pmu + p_ls + pw;
        let (start, end) = match block_idx {
            Self::BLOCK_MU => (0usize, pmu),
            Self::BLOCK_LOG_SIGMA => (pmu, pmu + p_ls),
            Self::BLOCK_WIGGLE => (pmu + p_ls, total),
            _ => return Ok(None),
        };
        if d_beta.len() != end - start {
            return Err(GamlssError::DimensionMismatch { reason: format!(
                "GaussianLocationScaleWiggleFamily block {block_idx} d_beta length mismatch: got {}, expected {}",
                d_beta.len(),
                end - start
            ) }.into());
        }
        let mut d_beta_flat = Array1::<f64>::zeros(total);
        d_beta_flat.slice_mut(s![start..end]).assign(d_beta);
        let d_joint = self
            .exact_newton_joint_hessian_directional_derivative_for_specs(
                block_states,
                None,
                &d_beta_flat,
            )?
            .ok_or_else(|| "missing Gaussian wiggle exact joint directional Hessian".to_string())?;
        Ok(Some(d_joint.slice(s![start..end, start..end]).to_owned()))
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_for_specs(block_states, None)
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_directional_derivative_for_specs(
            block_states,
            None,
            d_beta_flat,
        )
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_second_directional_derivative_for_specs(
            block_states,
            None,
            d_beta_u_flat,
            d_beta_v_flat,
        )
    }

    /// The joint gradient off the rows of the Hessian. The working sets below
    /// carry Gauss–Seidel responses, `z_mu = response − etaw` and
    /// `z_wiggle = response − eta_mu`: each absorbs the other block of the same
    /// linear predictor as an offset, so they are right for a blockwise solve
    /// and do not add up to the gradient of the joint likelihood (#2621).
    fn exact_newton_joint_gradient_evaluation(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        let Some((xmu, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        let loss_gradient = self.likelihood_rows(block_states, 0)?.gradient(&[&xmu, &x_ls])?;
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: self.log_likelihood_only(block_states)?,
            gradient: -loss_gradient,
        }))
    }

    fn exact_newton_joint_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_for_specs(block_states, Some(specs))
    }

    fn exact_newton_joint_hessian_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_directional_derivative_for_specs(
            block_states,
            Some(specs),
            d_beta_flat,
        )
    }

    fn exact_newton_joint_hessian_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_second_directional_derivative_for_specs(
            block_states,
            Some(specs),
            d_beta_u_flat,
            d_beta_v_flat,
        )
    }

    impl_location_scale_joint_psi_custom_family_hooks!("GaussianLocationScaleWiggleFamily");

    fn exact_newton_joint_psi_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        if hyper_layout.family_axis_count() != 0 {
            return Err("GaussianLocationScaleWiggleFamily does not declare family-owned hyper axes"
                .to_string());
        }
        if !self.exact_joint_supported() {
            return Ok(None);
        }
        Ok(Some(Arc::new(
            GaussianLocationScaleWiggleExactNewtonJointPsiWorkspace::new(
                self.clone(),
                block_states.to_vec(),
                specs,
                hyper_layout.design_derivative_blocks().to_vec(),
            )?,
        )))
    }

    /// Outer-aware joint ψ workspace with optional row subsample.
    ///
    /// The wiggle ψ workspace shares the generic `LocationScaleJointPsiWorkspace`
    /// with the non-wiggle GLS family, and the subsample is plumbed through
    /// the trait. The wiggle's `ws_psi_*_from_parts` impls currently drop the
    /// subsample and fall back to the full-data exact wiggle ψ path; see
    /// their inline rationale and the `apply_ht_mask_*` helpers used by the
    /// non-wiggle GLS family. Storing the subsample here keeps the workspace
    /// signature uniform across both families and leaves a hook for the
    /// follow-up that refactors the wiggle inline arrays into a weights
    /// struct so HT masking can be applied in one place. Even without that
    /// refactor, the total outer score under subsampling remains an unbiased
    /// estimator of the full-data outer score: HT-unbiased LL
    /// (`log_likelihood_only_with_options`) + HT-unbiased ρ-Hessian
    /// (`exact_newton_joint_hessian_workspace_with_options`) + exact-unbiased
    /// ψ (the wiggle workspace path) = unbiased.
    fn exact_newton_joint_psi_workspace_with_options(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        if hyper_layout.family_axis_count() != 0 {
            return Err("GaussianLocationScaleWiggleFamily does not declare family-owned hyper axes"
                .to_string());
        }
        if !self.exact_joint_supported() {
            return Ok(None);
        }
        Ok(Some(Arc::new(
            GaussianLocationScaleWiggleExactNewtonJointPsiWorkspace::new_with_subsample(
                self.clone(),
                block_states.to_vec(),
                specs,
                hyper_layout.design_derivative_blocks().to_vec(),
                options.outer_score_subsample.clone(),
            )?,
        )))
    }

    fn block_geometry(
        &self,
        block_states: &[ParameterBlockState],
        spec: &ParameterBlockSpec,
    ) -> Result<(DesignMatrix, Array1<f64>), String> {
        if spec.name != "wiggle" {
            return Ok((spec.design.clone(), spec.offset.clone()));
        }
        if block_states.is_empty() {
            return Err(GamlssError::UnsupportedConfiguration {
                reason: "Gaussian wiggle geometry requires mean block".to_string(),
            }
            .into());
        }
        let eta_mu = &block_states[Self::BLOCK_MU].eta;
        if eta_mu.len() != self.y.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: "Gaussian wiggle geometry input size mismatch".to_string(),
            }
            .into());
        }
        let x = self.wiggle_design(eta_mu.view())?;
        if x.ncols() != spec.design.ncols() {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "Gaussian dynamic wiggle design col mismatch: got {}, expected {}",
                    x.ncols(),
                    spec.design.ncols()
                ),
            }
            .into());
        }
        let nrows = x.nrows();
        Ok((
            DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
            Array1::zeros(nrows),
        ))
    }

    fn block_geometry_is_dynamic(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        self.hessian_workspace(block_states, specs, None)
    }

    /// The workspace over the outer row subsample, when `options` carries one.
    /// Every row's weights are multiplied by its inverse inclusion probability,
    /// so the joint Hessian is an unbiased estimate of the full-data one. The
    /// inner solve never installs a subsample.
    fn exact_newton_joint_hessian_workspace_with_options(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        let subsample = options.outer_score_subsample.as_ref();
        self.hessian_workspace(block_states, specs, subsample.map(|sample| sample.rows.as_slice()))
    }

    fn inner_coefficient_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        // Same gating as the workspace impl above: matrix-free fires when
        // `exact_joint_dense_block_designs` is satisfiable, which requires
        // both location and scale block designs to be present.
        self.exact_joint_supported()
            && matches!(
                self.exact_joint_dense_block_designs(Some(specs)),
                Ok(Some(_))
            )
    }
}

impl CustomFamilyGenerative for GaussianLocationScaleWiggleFamily {
    fn generativespec(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<GenerativeSpec, String> {
        validate_block_count::<GamlssError>(
            "GaussianLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        let eta_mu = &block_states[Self::BLOCK_MU].eta;
        let eta_wiggle = &block_states[Self::BLOCK_WIGGLE].eta;
        let eta_log_sigma = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let n = eta_mu.len();
        let mean = gamlss_rowwise_map(n, |i| eta_mu[i] + eta_wiggle[i]);
        let sigma = gamlss_rowwise_map(n, |i| {
            logb_sigma_from_eta_scalar(self.sigma_floor, eta_log_sigma[i])
        });
        Ok(GenerativeSpec {
            mean,
            noise: NoiseModel::Gaussian { sigma },
        })
    }
}
