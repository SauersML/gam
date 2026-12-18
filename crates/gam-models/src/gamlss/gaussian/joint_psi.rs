// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;
use gam_row_macros::row_atom;

// Stable local coordinates for the Gaussian location-scale row NLL. At the
// expansion point `delta_mu = delta_eta = 0`, the log-b link gives
// `sigma(eta + delta_eta) / sigma(eta) = (1-kappa) + kappa*exp(delta_eta)`.
// The perturbed standardized residual is therefore
// `(standardized_residual - delta_mu*inv_sigma) / scale_ratio`. Every runtime
// constant is already certified by `gaussian_diagonal_row_kernel`, so this one
// expression retains the production extreme-value semantics while build-time
// differentiation emits exact observed H, contracted t3, and contracted t4.
row_atom! {
    pub(crate) fn gaussian_normalized_row [generic, order2_at_zero, third_at_zero, fourth_at_zero](
        delta_mu,
        delta_eta;
        obs_weight: f64,
        standardized_residual: f64,
        inv_sigma: f64,
        kappa: f64
    ) {
        obs_weight * ln((1.0 - kappa) + kappa * exp(delta_eta))
            + 0.5
                * obs_weight
                * (standardized_residual - delta_mu * inv_sigma)
                * (standardized_residual - delta_mu * inv_sigma)
                / ((1.0 - kappa) + kappa * exp(delta_eta))
                / ((1.0 - kappa) + kappa * exp(delta_eta))
    }
}

#[derive(Clone)]
pub struct GaussianJointRowScalars {
    pub(crate) obs_weight: Array1<f64>,
    /// Stable `(y - mu) / sigma` at the expansion point.
    pub(crate) standardized_residual: Array1<f64>,
    /// Stable `1 / sigma` at the expansion point.
    pub(crate) inv_sigma: Array1<f64>,
    /// κ = (dσ/dη_ls)/σ for the active sigma link.
    /// The cross Hessian block H_{μ,ls} carries an overall κ factor and the
    /// scale-scale block H_{ls,ls} carries κ².
    pub(crate) kappa: Array1<f64>,
}

impl GaussianJointRowScalars {
    #[inline(always)]
    pub(crate) fn row(&self, row: usize) -> GaussianLsRow {
        GaussianLsRow {
            obs_weight: self.obs_weight[row],
            standardized_residual: self.standardized_residual[row],
            inv_sigma: self.inv_sigma[row],
            kappa: self.kappa[row],
        }
    }
}

/// One row of [`gaussian_normalized_row`] at its expansion point.
#[derive(Clone, Copy)]
pub(crate) struct GaussianLsRow {
    obs_weight: f64,
    standardized_residual: f64,
    inv_sigma: f64,
    kappa: f64,
}

impl GaussianLsRow {
    #[inline(always)]
    pub(crate) fn order2(&self) -> gam_math::jet_scalar::StaticOrder2Atom<2, 3, 3, 7> {
        gaussian_normalized_row_order2_at_zero(
            self.obs_weight,
            self.standardized_residual,
            self.inv_sigma,
            self.kappa,
        )
    }
}

/// The Hessian of [`gaussian_normalized_row`] is the OBSERVED one. With `r = y − μ`,
/// `w = a/σ²`, `m = rw`, `n = r²w` and `κ = dlogσ/dη` its entries are
///   `∂²ℓ/∂η_μ²      = w`              (observed ≡ expected),
///   `∂²ℓ/∂η_μ∂η_ls  = 2κm`            (expectation 0 at the truth),
///   `∂²ℓ/∂η_ls²     = κ′(a−n) + 2κ²n` (expectation 2κ²a).
/// The LAML criterion `−½log|H+S|` requires the OBSERVED penalized Hessian at
/// β̂ (Wood–Pya–Säfken 2016): the earlier block-Fisher object (#684/#566)
/// zeroed the cross entry and took the expectation of the last, which drops the
/// cross-block Schur deficit `H_σμ(H_μμ+S_μ)⁻¹H_μσ` and the fitted-residual
/// shrinkage `E[n̂]≈a(1−h_μ)` — both overstate σ-block information and bias
/// λ̂_σ upward on the flat scale surface (#1561: log-σ over-smoothing; same dof
/// genus as #2133). At a true-null/flat σ surface `n→a`, `m→0`, so observed →
/// Fisher and null behavior is unchanged (SPEC: defaults recover the null).
/// Indefiniteness of the observed joint Hessian is handled by the existing #365
/// modified-Newton reflection on the inner path and the spectral PD-floor on the
/// criterion log-det.
impl ChannelRow<2> for GaussianLsRow {
    #[inline(always)]
    fn gradient_hessian(&self) -> ([f64; 2], [[f64; 2]; 2]) {
        let atom = self.order2();
        (
            atom.gradient(),
            std::array::from_fn(|c| std::array::from_fn(|d| atom.hessian_at(c, d))),
        )
    }

    #[inline(always)]
    fn third(&self, z: &[f64; 2]) -> [[f64; 2]; 2] {
        gaussian_normalized_row_third_contracted_at_zero(
            self.obs_weight,
            self.standardized_residual,
            self.inv_sigma,
            self.kappa,
            z,
        )
    }

    #[inline(always)]
    fn fourth(&self, z: &[f64; 2], w: &[f64; 2]) -> [[f64; 2]; 2] {
        gaussian_normalized_row_fourth_contracted_at_zero(
            self.obs_weight,
            self.standardized_residual,
            self.inv_sigma,
            self.kappa,
            z,
            w,
        )
    }
}

/// Production [`gam_math::jet_tower::RowProgram`] for the normalized Gaussian
/// location-scale row NLL.
///
/// The program borrows the exact certified row constants consumed by the live
/// observed-Hessian and directional-weight paths. Its generic evaluator and
/// those specialized order-2/third/fourth paths are emitted from the same
/// `gaussian_normalized_row` declaration, so the parity oracle cannot retain
/// an independent copy of the likelihood expression.
pub struct GaussianJointRowProgram<'a> {
    rows: &'a GaussianJointRowScalars,
}

impl<'a> GaussianJointRowProgram<'a> {
    /// Bind the generic row program to one certified production scalar batch.
    pub fn new(rows: &'a GaussianJointRowScalars) -> Self {
        Self { rows }
    }

    fn require_row(&self, row: usize) -> Result<(), String> {
        if row >= self.rows.obs_weight.len() {
            return Err(format!(
                "GaussianJointRowProgram row {row} out of range for {} rows",
                self.rows.obs_weight.len()
            ));
        }
        Ok(())
    }
}

impl gam_math::jet_tower::RowProgram<2> for GaussianJointRowProgram<'_> {
    fn n_rows(&self) -> usize {
        self.rows.obs_weight.len()
    }

    fn primaries(&self, row: usize) -> Result<[f64; 2], String> {
        self.require_row(row)?;
        Ok([0.0, 0.0])
    }

    fn eval<S: gam_math::jet_scalar::JetScalar<2>>(
        &self,
        row: usize,
        p: &[S; 2],
    ) -> Result<S, String> {
        self.require_row(row)?;
        Ok(gaussian_normalized_row(
            &p[0],
            &p[1],
            self.rows.obs_weight[row],
            self.rows.standardized_residual[row],
            self.rows.inv_sigma[row],
            self.rows.kappa[row],
        ))
    }
}

pub(crate) fn gaussian_jointrow_scalars(
    y: &Array1<f64>,
    etamu: &Array1<f64>,
    eta_ls: &Array1<f64>,
    weights: &Array1<f64>,
    sigma_floor: f64,
) -> Result<GaussianJointRowScalars, String> {
    let nobs = y.len();
    if etamu.len() != nobs || eta_ls.len() != nobs || weights.len() != nobs {
        return Err(GamlssError::DimensionMismatch {
            reason: "Gaussian joint row scalar input size mismatch".to_string(),
        }
        .into());
    }
    let mut obs_weight = Array1::<f64>::uninit(nobs);
    let mut standardized_residual = Array1::<f64>::uninit(nobs);
    let mut inv_sigma = Array1::<f64>::uninit(nobs);
    let mut kappa = Array1::<f64>::uninit(nobs);
    let ln2pi = (2.0 * std::f64::consts::PI).ln();
    // Compute into an indexed temporary first. Parallel collection preserves
    // row order; scanning the results afterward reports the smallest failing
    // row deterministically and publishes no partially initialized scalar set.
    let certified: Vec<Result<GaussianDiagonalRowKernel, String>> = (0..nobs)
        .into_par_iter()
        .map(|i| {
            gaussian_diagonal_row_kernel(i, y[i], etamu[i], eta_ls[i], weights[i], sigma_floor, ln2pi)
        })
        .collect();
    for (i, row) in certified.into_iter().enumerate() {
        let row = row?;
        obs_weight[i].write(weights[i]);
        standardized_residual[i].write(row.standardized_residual);
        inv_sigma[i].write(row.inv_sigma);
        kappa[i].write(row.kappa);
    }
    // SAFETY: every `MaybeUninit` slot in each of these arrays was written
    // exactly once in the `for i in 0..nobs` loop above; no slot is read,
    // moved, or dropped before this point.
    let (obs_weight, standardized_residual, inv_sigma, kappa) = unsafe {
        (
            obs_weight.assume_init(),
            standardized_residual.assume_init(),
            inv_sigma.assume_init(),
            kappa.assume_init(),
        )
    };
    Ok(GaussianJointRowScalars {
        obs_weight,
        standardized_residual,
        inv_sigma,
        kappa,
    })
}

#[cfg(test)]
mod observed_single_source_oracle_tests {
    //! #932 doctrine oracle for the generated Gaussian location-scale row
    //! program and its OBSERVED joint-Hessian tower.
    //!
    //! Every score and Hessian of the family is a chain-rule projection
    //! of the symbolic order2/third/fourth lowerings emitted from
    //! `gaussian_normalized_row`. The generic nested-jet evaluator and the
    //! likelihood-only finite differences below are independent witnesses.
    //!
    //! MECHANICAL SOURCE (no hand math reused):
    //!  * The per-row negative log-likelihood is `ρ(μ,η)=−ℓ(μ,η)`, evaluated by
    //!    the production row kernel `gaussian_diagonal_row_kernel`.
    //!  * Its OBSERVED 2×2 Hessian in `(μ,η_ls)` and every directional chain are
    //!    taken by central finite differences of that likelihood alone.

    use super::*;
    use ndarray::array;

    /// The σ floor b these oracles evaluate the link at. The identities they
    /// check hold for every b > 0; a fixed fixture value keeps κ = e^η/(b+e^η)
    /// below 1 so the link's curvature terms are exercised.
    const ORACLE_SIGMA_FLOOR: f64 = 0.01;

    /// Row negative log-likelihood from the production kernel (likelihood only,
    /// no curvature coefficients involved).
    fn row_nll(y: f64, mu: f64, eta_ls: f64, a: f64) -> f64 {
        let ln2pi = (2.0 * std::f64::consts::PI).ln();
        -gaussian_diagonal_row_kernel(0, y, mu, eta_ls, a, ORACLE_SIGMA_FLOOR, ln2pi)
            .expect("representable Gaussian oracle row")
            .log_likelihood
    }

    /// Observed 2×2 Hessian of the row NLL in `(μ, η_ls)` by central FD.
    fn observed_hessian_fd(y: f64, mu: f64, eta_ls: f64, a: f64, h: f64) -> [[f64; 2]; 2] {
        let hmm = (row_nll(y, mu + h, eta_ls, a) - 2.0 * row_nll(y, mu, eta_ls, a)
            + row_nll(y, mu - h, eta_ls, a))
            / (h * h);
        let hll = (row_nll(y, mu, eta_ls + h, a) - 2.0 * row_nll(y, mu, eta_ls, a)
            + row_nll(y, mu, eta_ls - h, a))
            / (h * h);
        let hml = (row_nll(y, mu + h, eta_ls + h, a)
            - row_nll(y, mu + h, eta_ls - h, a)
            - row_nll(y, mu - h, eta_ls + h, a)
            + row_nll(y, mu - h, eta_ls - h, a))
            / (4.0 * h * h);
        [[hmm, hml], [hml, hll]]
    }

    /// The derivative at zero of a matrix that moves along a line, by central FD.
    fn drift_fd(along: impl Fn(f64) -> [[f64; 2]; 2], t: f64) -> [[f64; 2]; 2] {
        let (plus, minus) = (along(t), along(-t));
        std::array::from_fn(|c| std::array::from_fn(|d| (plus[c][d] - minus[c][d]) / (2.0 * t)))
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
        let band = tolerance * actual.abs().max(expected.abs()).max(1.0);
        assert!(
            (actual - expected).abs() <= band,
            "{label}: actual={actual:+.15e} expected={expected:+.15e} band={band:.3e}"
        );
    }

    fn assert_matrix_close(
        actual: &[[f64; 2]; 2],
        expected: &[[f64; 2]; 2],
        tolerance: f64,
        label: &str,
    ) {
        for row in 0..2 {
            for column in 0..2 {
                assert_close(
                    actual[row][column],
                    expected[row][column],
                    tolerance,
                    &format!("{label}[{row},{column}]"),
                );
            }
        }
    }

    fn row_scalars(y: f64, mu: f64, eta_ls: f64, a: f64) -> GaussianJointRowScalars {
        let floor = ORACLE_SIGMA_FLOOR;
        gaussian_jointrow_scalars(&array![y], &array![mu], &array![eta_ls], &array![a], floor)
            .expect("row scalars")
    }

    #[test]
    fn generated_gaussian_row_matches_generic_nested_jet_932() {
        use gam_math::jet_tower::{
            program_fourth_contracted, program_row_kernel, program_third_contracted,
        };

        let cases = [
            (0.3, -0.4, 1.7, [0.5, -0.7], [-0.3, 0.8], 0.55),
            (0.3, -0.4, 1.0, [0.5, -0.7], [0.8, 0.2], 0.55),
            (-1.2, 0.7, 2.5, [1.1, 0.3], [-0.6, 0.9], -0.9),
            (0.0, 1.5, 0.4, [-0.2, 0.9], [0.4, -0.5], 0.35),
            (2.4, -1.1, 0.8, [0.6, -0.4], [-0.3, 0.7], 1.7),
            (-0.6, 0.2, 3.3, [0.8, -1.0], [0.5, 0.4], -1.1),
        ];
        for (mu, eta_ls, a, u, v, y) in cases {
            let rows = row_scalars(y, mu, eta_ls, a);
            let program = GaussianJointRowProgram::new(&rows);
            let row = rows.row(0);
            let at = format!("μ={mu} η={eta_ls} a={a}");
            let (jet_value, jet_score, jet_hessian) =
                program_row_kernel(&program, 0).expect("generic order2");
            let (score, hessian) = row.gradient_hessian();
            assert_close(row.order2().value(), jet_value, 1e-12, &format!("value at {at}"));
            for axis in 0..2 {
                let label = format!("score[{axis}] at {at}");
                assert_close(score[axis], jet_score[axis], 1e-12, &label);
            }
            assert_matrix_close(&hessian, &jet_hessian, 1e-12, &format!("H at {at}"));
            let jet = program_third_contracted(&program, 0, &u).expect("generic third");
            assert_matrix_close(&row.third(&u), &jet, 1e-9, &format!("dH at {at}"));
            let jet = program_fourth_contracted(&program, 0, &u, &v).expect("generic fourth");
            assert_matrix_close(&row.fourth(&u, &v), &jet, 1e-9, &format!("d²H at {at}"));
        }
    }

    #[test]
    fn observed_joint_row_coeffs_match_likelihood_fd_single_source() {
        // Residual-dependent cases: y ≠ μ so the cross and (ls,ls) observed
        // weights are material (not the Fisher limit m→0, n→a).
        let cases = [
            (0.3_f64, -0.4_f64, 1.0_f64, 0.55_f64),
            (-1.2, 0.7, 2.5, -0.9),
            (0.0, 1.5, 0.4, 0.35),
            (2.4, -1.1, 0.8, 1.7),
            (-0.6, 0.2, 3.3, -1.1),
        ];
        let h = 1e-4;
        for (mu, eta_ls, a, y) in cases {
            assert_matrix_close(
                &row_scalars(y, mu, eta_ls, a).row(0).gradient_hessian().1,
                &observed_hessian_fd(y, mu, eta_ls, a, h),
                1e-5,
                &format!("observed H at μ={mu} η={eta_ls} y={y}"),
            );
        }
    }

    #[test]
    fn first_directional_weights_match_observed_finite_difference() {
        // Pin the third derivative to a central FD of the observed Hessian
        // along the β-direction (μ += t·ξμ, η_ls += t·ξls).
        let cases = [
            (0.3_f64, -0.4_f64, 1.0_f64, 0.5_f64, -0.7_f64, 0.55_f64),
            (-1.2, 0.7, 2.5, 1.1, 0.3, -0.9),
            (0.0, 1.5, 0.4, -0.2, 0.9, 0.35),
            (2.4, -1.1, 0.8, 0.6, -0.4, 1.7),
        ];
        for (mu, eta_ls, a, xi_mu, xi_ls, y) in cases {
            let along = |t: f64| {
                let moved = row_scalars(y, mu + t * xi_mu, eta_ls + t * xi_ls, a);
                moved.row(0).gradient_hessian().1
            };
            assert_matrix_close(
                &row_scalars(y, mu, eta_ls, a).row(0).third(&[xi_mu, xi_ls]),
                &drift_fd(along, 1e-6),
                1e-5,
                &format!("dH at μ={mu} η={eta_ls}"),
            );
        }
    }

    #[test]
    fn second_directional_weights_match_first_directional_finite_difference() {
        // Pin the fourth derivative along (u, v) to a central FD along v of the
        // third derivative along u.
        let cases = [
            (
                0.3_f64, -0.4_f64, 1.0_f64, 0.5_f64, -0.7_f64, 0.8_f64, 0.2_f64, 0.55_f64,
            ),
            (-1.2, 0.7, 2.5, 1.1, 0.3, -0.6, 0.9, -0.9),
            (0.0, 1.5, 0.4, -0.2, 0.9, 0.4, -0.5, 0.35),
        ];
        for (mu, eta_ls, a, xi_mu_u, xi_ls_u, xi_mu_v, xi_ls_v, y) in cases {
            let (u, v) = ([xi_mu_u, xi_ls_u], [xi_mu_v, xi_ls_v]);
            let along = |t: f64| {
                row_scalars(y, mu + t * xi_mu_v, eta_ls + t * xi_ls_v, a).row(0).third(&u)
            };
            assert_matrix_close(
                &row_scalars(y, mu, eta_ls, a).row(0).fourth(&u, &v),
                &drift_fd(along, 1e-5),
                1e-4,
                &format!("d²H at μ={mu} η={eta_ls}"),
            );
        }
    }
}
