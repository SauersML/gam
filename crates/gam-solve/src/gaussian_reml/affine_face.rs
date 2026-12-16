//! Gaussian REML restricted to an affine coefficient face `β = β₀ + Zγ`.
//!
//! Put the anchor `β₀` at the face's point of least penalty, `ZᵀSβ₀ = 0`. The
//! penalized deviance then separates,
//!
//! ```text
//!   ‖y − Xβ₀ − XZγ‖²_W + λ·(γᵀZᵀSZγ + κ),   κ = β₀ᵀSβ₀,
//! ```
//!
//! so the face's profile is the ordinary closed form of the tangent problem
//! `(XZ, y − Xβ₀, ZᵀSZ)` with `λκ` added to its residual deviance. It shares that
//! problem's penalty range, ρ domain and certified search, and a trial `ρ` costs
//! one sweep over the tangent spectrum with no pass over the rows.

use super::*;

/// The REML problem of one affine face.
pub(crate) struct AffineFaceReml {
    /// Orthonormal tangent basis `Z`, `p × k`; `k = 0` at a vertex.
    tangent_basis: Array2<f64>,
    /// `β₀`, `p × 1`.
    anchor: Array2<f64>,
    /// `κ = β₀ᵀSβ₀`.
    fixed_penalty_energy: f64,
    /// The tangent problem for the response `y − Xβ₀`.
    tangent: GaussianRemlPrepared,
}

/// One smoothing strength on the face.
pub(crate) struct AffineFaceFit {
    pub(crate) rho: f64,
    pub(crate) lambda: f64,
    pub(crate) coefficients: Array2<f64>,
    pub(crate) score: f64,
    pub(crate) edf: f64,
}

impl AffineFaceReml {
    /// `particular` is any point of the face and `tangent_basis` an orthonormal
    /// basis of its directions.
    pub(crate) fn new(
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        penalty: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        tangent_basis: Array2<f64>,
        particular: Array2<f64>,
    ) -> Result<Self, EstimationError> {
        let penalty = canonicalize_penalty(penalty);
        let response = &y - &dense_ab(x, particular.view());
        if tangent_basis.ncols() == 0 {
            return Ok(Self {
                fixed_penalty_energy: range_penalty_energy(&penalty, &particular)?,
                tangent: vertex_problem(response.view(), weights),
                tangent_basis,
                anchor: particular,
            });
        }
        let tangent_design = dense_ab(x, tangent_basis.view());
        let tangent_penalty = dense_atb(
            tangent_basis.view(),
            dense_ab(penalty.view(), tangent_basis.view()).view(),
        );
        let mut tangent = prepare_gaussian_reml(
            tangent_design.view(),
            response.view(),
            tangent_penalty.view(),
            Some(weights),
            None,
        )?;

        // Slide the particular point to the face's least penalty. In the pencil's
        // modes that is `γ = −M·diag(δ⁺, 1)·Mᵀ·ZᵀSβ`, the unit entries being the
        // data-null modes. The response moves by `−XZγ`, which lies in the design's
        // column space: only the modal coordinates change, by `δ⁺·Bᵀ·ZᵀSβ`.
        let slope = dense_atb(
            tangent_basis.view(),
            dense_ab(penalty.view(), particular.view()).view(),
        );
        let cache = &tangent.cache;
        let mut modal_shift = dense_atb(cache.coefficient_basis.view(), slope.view());
        for (mut row, delta) in modal_shift
            .rows_mut()
            .into_iter()
            .zip(PenaltyRangeSpectrum::of(cache).iter())
        {
            row.mapv_inplace(|value| if delta > 0.0 { value / delta } else { 0.0 });
        }
        let mut slide = dense_ab(cache.coefficient_basis.view(), modal_shift.view());
        if cache.data_null_basis.ncols() > 0 {
            let null_slope = dense_atb(cache.data_null_basis.view(), slope.view());
            slide += &dense_ab(cache.data_null_basis.view(), null_slope.view());
        }
        let anchor = &particular - &dense_ab(tangent_basis.view(), slide.view());

        tangent.projected_rhs += &modal_shift;
        tangent.projected_rhs_squared = tangent.projected_rhs.mapv(|value| value * value);
        // `ywy` only scales the rounding bounds, so it keeps the larger of the two
        // responses the modal coordinates were formed from.
        let shifted = tangent.unpenalized_residual[0] + tangent.projected_rhs_squared.sum();
        tangent.ywy[0] = tangent.ywy[0].max(shifted);

        Ok(Self {
            fixed_penalty_energy: range_penalty_energy(&penalty, &anchor)?,
            tangent_basis,
            anchor,
            tangent,
        })
    }

    pub(crate) fn rho_domain(&self) -> (f64, f64) {
        self.tangent.cache.resolvability_rho_domain()
    }

    /// Residual degrees of freedom `ν`.
    pub(crate) fn residual_df(&self) -> f64 {
        self.tangent.nu()
    }

    /// The rank of `ZᵀSZ`. The pencil counts the directions the data see; the
    /// data-null modes are penalized as well.
    pub(crate) fn penalty_rank(&self) -> usize {
        self.tangent.cache.penalty_rank + self.tangent.cache.data_null_basis.ncols()
    }

    /// `Z(ZᵀHZ)⁻¹Zᵀ`, the response kernel of the face.
    pub(crate) fn response_kernel(&self, lambda: f64) -> Result<Array2<f64>, EstimationError> {
        self.lift(|cache| gaussian_reml_inverse_hessian_from_cache(cache, lambda))
    }

    /// `Z(ZᵀSZ)⁺Zᵀ`.
    pub(crate) fn penalty_pseudoinverse(&self) -> Result<Array2<f64>, EstimationError> {
        self.lift(gaussian_reml_penalty_pseudoinverse_from_cache)
    }

    fn lift(
        &self,
        tangent_matrix: impl FnOnce(&GaussianRemlEigenCache) -> Result<Array2<f64>, EstimationError>,
    ) -> Result<Array2<f64>, EstimationError> {
        let (p, k) = self.tangent_basis.dim();
        if k == 0 {
            return Ok(Array2::zeros((p, p)));
        }
        let matrix = tangent_matrix(&self.tangent.cache)?;
        let half = dense_ab(self.tangent_basis.view(), matrix.view());
        Ok(dense_ab(half.view(), self.tangent_basis.t()))
    }

    fn evaluate(&self, rho: f64) -> ObjectiveEval {
        let cache = &self.tangent.cache;
        let (logdet_term, edf) = gaussian_reml_logdet_term(cache, rho, 1.0);
        let mut parts = dispersion_residual_parts(
            cache,
            self.tangent.unpenalized_residual.view(),
            self.tangent.projected_rhs_squared.view(),
            0,
            rho,
        );
        // `d/dρ` leaves `e^ρκ` unchanged, so it enters all three sums alike.
        let fixed = rho.exp() * self.fixed_penalty_energy;
        parts.penalized_residual += fixed;
        parts.dp_grad += fixed;
        parts.dp_hess += fixed;
        parts.dp_hess_magnitude += fixed;
        let mut value = ObjectiveEval {
            cost: 0.0,
            grad: 0.0,
            hess: 0.0,
            edf,
            cost_roundoff: 0.0,
            hess_roundoff: 0.0,
        };
        value += logdet_term;
        value += dispersion_term_from_parts(
            parts,
            self.tangent.ywy[0],
            cache.penalty_eigenvalues.len() + 1,
            spectrum_perturbation(cache, rho),
            self.residual_df(),
        );
        value += self.tangent.observation_measure;
        value
    }

    /// The face at one smoothing strength.
    fn at(&self, rho: f64) -> Result<AffineFaceFit, EstimationError> {
        let lambda = gam_problem::checked_exp_log_strength(rho)
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        let value = self.evaluate(rho);
        let mut coefficients = self.anchor.clone();
        if self.tangent_basis.ncols() > 0 {
            coefficients += &dense_ab(
                self.tangent_basis.view(),
                self.tangent.coefficients(lambda).view(),
            );
        }
        Ok(AffineFaceFit {
            rho,
            lambda,
            coefficients,
            score: value.cost,
            edf: value.edf,
        })
    }

    /// The face's global REML minimum on its ρ domain, by the certified
    /// enumeration of stationary points the unconstrained fit uses. `init_rho` is a
    /// hint for the root refinement and never a candidate.
    pub(crate) fn optimize(&self, init_rho: f64) -> Result<AffineFaceFit, EstimationError> {
        let cache = &self.tangent.cache;
        let (lower, upper) = self.rho_domain();
        validate_reml_profile_residuals(
            cache,
            self.tangent.ywy.view(),
            self.tangent.unpenalized_residual.view(),
            self.tangent.projected_rhs_squared.view(),
            self.tangent.n_effective,
            lower,
        )?;
        // With no penalized tangent direction and no fixed energy the score does not
        // depend on ρ.
        if cache.penalty_rank == 0 && self.fixed_penalty_energy == 0.0 {
            return self.at(init_rho.clamp(lower, upper));
        }
        let selected = enumerate_and_select_rho(
            |rho| self.evaluate(rho),
            |a, b| {
                reml_deriv_enclosure_with_fixed_energy(
                    cache,
                    self.tangent.unpenalized_residual.view(),
                    self.tangent.projected_rhs_squared.view(),
                    1,
                    self.residual_df(),
                    self.fixed_penalty_energy,
                    a,
                    b,
                )
            },
            Some(init_rho),
            (lower, upper),
            None,
        )?;
        self.at(selected.rho)
    }
}

/// The tangent problem of a vertex: no free coefficient, so the whole response is
/// unpenalized residual.
fn vertex_problem(
    response: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> GaussianRemlPrepared {
    let residual: f64 = response
        .column(0)
        .iter()
        .zip(weights)
        .map(|(&value, &weight)| weight * value * value)
        .sum();
    let empty = || Array2::<f64>::zeros((0, 0));
    GaussianRemlPrepared {
        cache: GaussianRemlEigenCache {
            penalty_eigenvalues: Array1::zeros(0),
            eigenvectors: empty(),
            coefficient_basis: empty(),
            data_null_basis: empty(),
            xtwx_fingerprint: 0,
            penalty_fingerprint: 0,
            logdet_xtwx: 0.0,
            logdet_penalty_positive: 0.0,
            penalty_rank: 0,
            nullity: 0,
        },
        ywy: Array1::from_elem(1, residual),
        projected_rhs_squared: Array2::zeros((0, 1)),
        projected_rhs: Array2::zeros((0, 1)),
        unpenalized_residual: Array1::from_elem(1, residual),
        n_effective: weighted_row_count(weights),
        n_outputs: 1,
        observation_measure: gaussian_reml_observation_measure(weights, 1),
    }
}

/// `βᵀSβ` over the directions [`penalty_range_tolerance`] calls penalized, as a sum
/// of squares. A null direction's rounding would otherwise be multiplied by `λ`.
fn range_penalty_energy(
    penalty: &Array2<f64>,
    beta: &Array2<f64>,
) -> Result<f64, EstimationError> {
    let (eigenvalues, eigenvectors) = penalty
        .eigh(Side::Lower)
        .map_err(EstimationError::EigendecompositionFailed)?;
    let tolerance = penalty_range_tolerance(eigenvalues.view());
    let modal = eigenvectors.t().dot(&beta.column(0));
    Ok(eigenvalues
        .iter()
        .zip(modal.iter())
        .filter(|&(&eigenvalue, _)| eigenvalue > tolerance)
        .map(|(&eigenvalue, &coordinate)| eigenvalue * coordinate * coordinate)
        .sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Quadratic design in `t`, unequal weights, and the face `β₂ = 0.1`.
    fn face(penalty: &Array2<f64>, scale: f64) -> (Array2<f64>, Array2<f64>, Array1<f64>, AffineFaceReml) {
        let n = 16usize;
        let t = |row: usize| -1.0 + 2.0 * row as f64 / (n - 1) as f64;
        let x = Array2::from_shape_fn((n, 3), |(row, col)| t(row).powi(col as i32));
        let y = Array2::from_shape_fn((n, 1), |(row, _)| {
            let t = t(row);
            scale * (0.2 - 0.4 * t - 1.8 * t * t + 0.02 * (3.0 * t).sin())
        });
        let weights = Array1::from_shape_fn(n, |row| 0.7 + 0.6 * row as f64 / (n - 1) as f64);
        let face = AffineFaceReml::new(
            x.view(),
            y.view(),
            penalty.view(),
            weights.view(),
            array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            array![[0.0], [0.0], [0.1]],
        )
        .expect("the face has a REML problem");
        (x, y, weights, face)
    }

    fn full_rank_penalty() -> Array2<f64> {
        array![[0.30, 0.05, 0.08], [0.05, 1.00, 0.12], [0.08, 0.12, 1.20]]
    }

    fn rank_one_penalty() -> Array2<f64> {
        let root = array![[1.0, -1.0, 0.5]];
        root.t().dot(&root)
    }

    /// The spectral profile equals the criterion written out from its definition:
    /// normal equations on the face, both log-determinants, the penalized deviance
    /// of the full coefficient vector, and the observation measure.
    #[test]
    fn the_profile_is_the_written_out_criterion_on_the_face() {
        for (penalty, rank) in [(full_rank_penalty(), 2usize), (rank_one_penalty(), 1)] {
            let (x, y, weights, face) = face(&penalty, 1.0);
            for rho in [-3.0_f64, 0.0, 2.5] {
                let lambda = rho.exp();
                let wx = &x * &weights.view().insert_axis(Axis(1));
                let h = x.t().dot(&wx) + &penalty * lambda;
                let particular = array![0.0, 0.0, 0.1];
                let rhs = wx.t().dot(&y.column(0)) - h.dot(&particular);
                let det = h[[0, 0]] * h[[1, 1]] - h[[0, 1]] * h[[1, 0]];
                let beta = array![
                    (h[[1, 1]] * rhs[0] - h[[0, 1]] * rhs[1]) / det,
                    (h[[0, 0]] * rhs[1] - h[[1, 0]] * rhs[0]) / det,
                    0.1
                ];
                let residual = &y.column(0) - &x.dot(&beta);
                let deviance = residual.dot(&(&residual * &weights))
                    + lambda * beta.dot(&penalty.dot(&beta));
                let logdet_penalty = if rank == 2 {
                    (penalty[[0, 0]] * penalty[[1, 1]] - penalty[[0, 1]].powi(2)).ln()
                } else {
                    (penalty[[0, 0]] + penalty[[1, 1]]).ln()
                };
                let nu = (x.nrows() - (2 - rank)) as f64;
                let expected = 0.5 * (det.ln() - logdet_penalty - rank as f64 * rho)
                    + 0.5 * nu * (1.0 + (2.0 * std::f64::consts::PI * deviance / nu).ln())
                    - 0.5 * weights.iter().map(|weight| weight.ln()).sum::<f64>();
                let fit = face.at(rho).unwrap();
                assert!(
                    (fit.score - expected).abs() <= 1e-10 * (1.0 + expected.abs()),
                    "rank {rank}, rho {rho}: score {} against {expected}",
                    fit.score
                );
                for (index, &value) in beta.iter().enumerate() {
                    assert!((fit.coefficients[[index, 0]] - value).abs() <= 1e-10);
                }
            }
        }
    }

    /// The slope and curvature are the score's, including the fixed energy's part,
    /// and the profile stays resolved where `λ` is far past the data.
    #[test]
    fn a_rank_deficient_face_stays_resolved_at_large_strength_2831() {
        for penalty in [full_rank_penalty(), rank_one_penalty()] {
            let (_, _, _, face) = face(&penalty, 1.0);
            let step = 1e-4;
            for rho in [-1.0, 3.0] {
                let (below, center, above) =
                    (face.evaluate(rho - step), face.evaluate(rho), face.evaluate(rho + step));
                assert!((center.grad - (above.cost - below.cost) / (2.0 * step)).abs() < 1e-7);
                assert!((center.hess - (above.grad - below.grad) / (2.0 * step)).abs() < 1e-7);
            }
        }
        let (x, _, _, face) = face(&rank_one_penalty(), 1.0);
        let (high, limit) = (face.at(30.0).unwrap(), face.at(35.0).unwrap());
        for fit in [&high, &limit] {
            assert!(fit.score.is_finite());
            assert!((fit.coefficients[[2, 0]] - 0.1).abs() < 1e-12);
            let roughness = array![[1.0, -1.0, 0.5]].dot(&fit.coefficients)[[0, 0]];
            assert!(roughness.abs() < 1e-10, "penalized direction {roughness}");
        }
        let gap = x.dot(&(&high.coefficients - &limit.coefficients));
        assert!(gap.iter().all(|value| value.abs() < 1e-9));
    }

    /// The fit is the bisected root of the exact slope, whatever the hint.
    #[test]
    fn the_smoothing_strength_does_not_depend_on_the_hint() {
        let (_, _, _, face) = face(&full_rank_penalty(), 1.0);
        let (lower, upper) = face.rho_domain();
        let (mut below, mut above) = (lower, upper);
        assert!(face.evaluate(below).grad < 0.0 && face.evaluate(above).grad > 0.0);
        while above - below > 4.0 * f64::EPSILON * (1.0 + above.abs()) {
            let middle = 0.5 * (below + above);
            if face.evaluate(middle).grad < 0.0 { below = middle } else { above = middle }
        }
        for hint in [lower, -8.0, 0.0, 1.0, 8.0, upper] {
            let fit = face.optimize(hint).unwrap_or_else(|error| panic!("hint {hint}: {error}"));
            assert!((fit.rho - below).abs() <= 1e-8, "hint {hint}: {} against {below}", fit.rho);
        }
    }

    /// A ridge below the penalty's range tolerance is no penalized direction, in the
    /// rank as in the spectrum, so it cannot move the fit. The face's own rank used to
    /// count it while the spectrum did not.
    #[test]
    fn a_ridge_below_the_range_tolerance_does_not_move_the_fit() {
        let penalty = rank_one_penalty() * 1.0e4;
        let ridged = &penalty + &(Array2::<f64>::eye(3) * 1.0e-9);
        let (_, _, _, exact) = face(&penalty, 1.0);
        let (_, _, _, perturbed) = face(&ridged, 1.0);
        assert_eq!(exact.penalty_rank(), 1);
        assert_eq!(perturbed.penalty_rank(), 1);
        let (exact, perturbed) = (exact.optimize(0.0).unwrap(), perturbed.optimize(0.0).unwrap());
        assert!((exact.rho - perturbed.rho).abs() < 1e-6);
        assert!(
            (&exact.coefficients - &perturbed.coefficients).iter().all(|gap| gap.abs() < 1e-7)
        );
    }

    /// The slope at the optimum of a poorly scaled response is resolved: the search
    /// brackets a sign change instead of asking a rounded score to decrease.
    #[test]
    fn every_response_scale_has_a_certified_optimum() {
        for exponent in -6..=6 {
            let (_, _, _, face) = face(&full_rank_penalty(), 10.0_f64.powi(exponent));
            face.optimize(0.0)
                .unwrap_or_else(|error| panic!("response scale 1e{exponent}: {error}"));
        }
    }

    /// A vertex has no free coefficient: the anchor is the fit.
    #[test]
    fn a_vertex_returns_its_own_point() {
        let x = Array2::from_shape_fn((6, 2), |(row, col)| (row as f64).powi(col as i32));
        let y = Array2::from_shape_fn((6, 1), |(row, _)| 1.0 + 0.3 * (row as f64).sin());
        let weights = Array1::<f64>::ones(6);
        let point = array![[0.5], [0.25]];
        let vertex = AffineFaceReml::new(
            x.view(),
            y.view(),
            Array2::<f64>::eye(2).view(),
            weights.view(),
            Array2::zeros((2, 0)),
            point.clone(),
        )
        .unwrap();
        let fit = vertex.optimize(0.0).unwrap();
        assert_eq!(fit.coefficients, point);
        assert_eq!(fit.edf, 0.0);
        assert!(fit.score.is_finite());
        assert_eq!(vertex.response_kernel(fit.lambda).unwrap(), Array2::<f64>::zeros((2, 2)));
    }
}
