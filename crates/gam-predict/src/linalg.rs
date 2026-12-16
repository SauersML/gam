use gam_linalg::matrix::{DesignMatrix, FactorizedSystem, SymmetricMatrix};
use gam_models::survival::location_scale::factorize_psd_covariance;
use gam_problem::EstimationError;
use gam_runtime::resource::prediction_chunk_rows;
use gam_solve::constrained_posterior::ConstrainedPosteriorCorrection;
use ndarray::{Array1, Array2, Zip, s};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::array::from_fn;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::OnceLock;

pub enum PredictionCovarianceBackend<'a> {
    Dense(&'a Array2<f64>),
    Factorized {
        factor: Box<dyn FactorizedSystem>,
        dim: usize,
        /// Multiplicative dispersion `φ` applied to the result of the solve.
        ///
        /// The fallback backend factorizes the *unscaled* penalized Hessian
        /// `H = X'WX + S`, but the module invariant is `Vb = φ · H^{-1}`.
        /// Without this scale the variance computed via
        /// `H^{-1} rhs` would silently drop `φ` and disagree with the stored
        /// `beta_covariance()` (which is already φ-scaled).
        phi_scale: f64,
        /// Factored variance removed by inequality truncation. The lift already
        /// lives on the same φ-scaled covariance metric returned by this
        /// backend, so it is subtracted after the ambient precision solve. It
        /// is the truncation of the ambient covariance this backend applies:
        /// the conditional one's, or `Vp`'s own when `smoothing_factor` is set.
        constrained_correction: Option<Cow<'a, ConstrainedPosteriorCorrection>>,
        /// The smoothing correction's square-root factor `B` on the active
        /// coordinates, when the backend applies the smoothing-corrected
        /// `Vp = Vb + B·Bᵀ` of a fit whose inference stayed factorized (#3283).
        smoothing_factor: Option<Array2<f64>>,
        /// The coefficient gauge's section `T` when the factorized precision
        /// lives on active coordinates `θ` of `β = T·θ + a` rather than on the
        /// saved coefficients. The backend then applies `T·Cov(θ)·Tᵀ`, the
        /// covariance of the saved coefficients; the affine shift moves no
        /// covariance.
        gauge_lift: Option<&'a Array2<f64>>,
    },
    /// The smoothing-corrected law of a constrained fit whose inference stayed
    /// factorized (gam#3229): the equally weighted mixture of its node laws,
    /// each a factorized truncated backend, with the nodes' mean spread,
    /// `V = Σ_i w_i V_i + S·Sᵀ`, `S[:, i] = √w_i·(m_i − m̄)`. A linear operator
    /// like the other two, so every consumer of `apply_columns` reads it
    /// unchanged; the cost is one solve per node per application.
    Mixture {
        components: Vec<PredictionCovarianceBackend<'a>>,
        spread: Array2<f64>,
    },
}

impl<'a> PredictionCovarianceBackend<'a> {
    pub fn from_dense(covariance: &'a Array2<f64>) -> Self {
        Self::Dense(covariance)
    }

    /// A factorized backend from a precision the caller already factored:
    /// `φ·M⁻¹` with the truncation `constrained_correction` removed (gam#3229,
    /// one node of a smoothing mixture).
    pub fn from_factor(
        factor: Box<dyn FactorizedSystem>,
        dim: usize,
        phi: f64,
        constrained_correction: Option<ConstrainedPosteriorCorrection>,
    ) -> Result<Self, String> {
        if !(phi.is_finite() && phi >= 0.0) {
            return Err(format!(
                "prediction precision backend requires a finite non-negative coefficient-covariance \
                 scale, got {phi}"
            ));
        }
        Ok(Self::Factorized {
            factor,
            dim,
            phi_scale: phi,
            constrained_correction: constrained_correction.map(Cow::Owned),
            smoothing_factor: None,
            gauge_lift: None,
        })
    }

    /// The equally weighted mixture of `components` with the nodes' mean
    /// spread `spread` (see [`Self::Mixture`]).
    pub fn mixture(components: Vec<Self>, spread: Array2<f64>) -> Result<Self, String> {
        if components.is_empty() || spread.ncols() != components.len() {
            return Err(format!(
                "a prediction covariance mixture needs one spread column per component, got {} \
                 component(s) and {} column(s)",
                components.len(),
                spread.ncols()
            ));
        }
        if let Some(index) = components
            .iter()
            .position(|component| component.nrows() != spread.nrows())
        {
            return Err(format!(
                "prediction covariance mixture component {index} has {} rows against a {}-row \
                 spread",
                components[index].nrows(),
                spread.nrows()
            ));
        }
        Ok(Self::Mixture { components, spread })
    }

    /// Factorize the penalized Hessian and multiply the resulting `H^{-1} rhs`
    /// by the supplied dispersion `φ`, so the backend returns `φ · H^{-1} rhs`
    /// (i.e. the `Vb = φ · H^{-1}` covariance application).
    pub(crate) fn from_factorized_hessian_scaled(
        hessian: SymmetricMatrix,
        phi: f64,
    ) -> Result<Self, String> {
        Self::from_factorized_hessian_scaled_with_correction(hessian, phi, None)
    }

    pub fn from_factorized_hessian_scaled_with_correction(
        hessian: SymmetricMatrix,
        phi: f64,
        constrained_correction: Option<&'a ConstrainedPosteriorCorrection>,
    ) -> Result<Self, String> {
        if hessian.nrows() != hessian.ncols() {
            return Err(format!(
                "prediction precision backend requires a square Hessian, got {}x{}",
                hessian.nrows(),
                hessian.ncols()
            ));
        }
        let has_nonzero = match &hessian {
            SymmetricMatrix::Dense(m) => m.iter().any(|v| v.abs() > 0.0),
            SymmetricMatrix::Sparse(m) => {
                let (_, vals) = m.parts();
                vals.iter().any(|v| v.abs() > 0.0)
            }
        };
        if !has_nonzero {
            return Err("prediction precision backend requires a non-zero Hessian".to_string());
        }
        // `phi` is the coefficient-covariance scale of `Vb = phi * H^{-1}`.
        // Zero is a legitimate value (the exact-fit profiled Gaussian, whose
        // stored dense `Vb` is `0 * H^{-1}`), so it is applied as-is; a
        // non-finite or negative scale is not a covariance scale at all and is
        // refused rather than replaced by 1, which would silently publish the
        // unscaled `H^{-1}` as `Vb`.
        if !(phi.is_finite() && phi >= 0.0) {
            return Err(format!(
                "prediction precision backend requires a finite non-negative coefficient-covariance \
                 scale, got {phi}"
            ));
        }
        let dim = hessian.nrows();
        // A persisted penalized Hessian `X'WX + S`: the design half comes
        // from `fast_xt_diag_x`, which mirrors, so only the penalty Gram —
        // at most `dim` accumulated rows — can leave the triangles apart.
        let factor = hessian.factorize(gam_linalg::roundoff::SymmetricAssembly::penalized_gram(
            0, dim,
        ))?;
        let phi_scale = phi;
        Ok(Self::Factorized {
            factor,
            dim,
            phi_scale,
            constrained_correction: constrained_correction.map(Cow::Borrowed),
            smoothing_factor: None,
            gauge_lift: None,
        })
    }

    /// Carry a conditional factorized backend (built with no truncation) to
    /// the smoothing-corrected law `Vp = Vb + B·Bᵀ` of a fit whose inference
    /// stayed factorized (#3283). `smoothing_factor` is `B` on the backend's
    /// active coordinates. Only an unconstrained law takes it: a constrained
    /// fit's corrected law is the θ-mixture of dense truncated node laws
    /// (gam#3229), which no factorized backend represents, and its caller
    /// refuses before reaching here.
    pub fn with_smoothing_correction(self, smoothing_factor: Array2<f64>) -> Result<Self, String> {
        let Self::Factorized {
            factor,
            dim,
            phi_scale,
            constrained_correction,
            smoothing_factor: previous,
            gauge_lift,
        } = self
        else {
            return Err(
                "a dense prediction covariance already carries its smoothing correction; only a \
                 factorized precision takes the correction's factor"
                    .to_string(),
            );
        };
        if constrained_correction.is_some() || previous.is_some() || gauge_lift.is_some() {
            return Err(
                "the smoothing correction's factor joins a conditional factorized precision \
                 before any truncation or gauge lift"
                    .to_string(),
            );
        }
        if smoothing_factor.nrows() != dim {
            return Err(format!(
                "the smoothing correction factor has {} rows but the factorized precision is \
                 {dim}x{dim}",
                smoothing_factor.nrows()
            ));
        }
        Ok(Self::Factorized {
            factor,
            dim,
            phi_scale,
            constrained_correction: None,
            smoothing_factor: Some(smoothing_factor),
            gauge_lift: None,
        })
    }

    /// Carry a factorized active-coordinate precision to the saved coefficient
    /// frame through the coefficient gauge section `T` (#1561).
    pub fn with_gauge_lift(self, lift: &'a Array2<f64>) -> Result<Self, String> {
        match self {
            Self::Dense(covariance) => Err(format!(
                "a dense {}x{} prediction covariance is already on the saved coefficients; \
                 only a factorized active-coordinate precision takes a gauge lift",
                covariance.nrows(),
                covariance.ncols()
            )),
            Self::Factorized {
                factor,
                dim,
                phi_scale,
                constrained_correction,
                smoothing_factor,
                ..
            } => {
                if lift.ncols() != dim {
                    return Err(format!(
                        "the coefficient gauge lifts {} active coordinates but the factorized \
                         precision is {dim}x{dim}",
                        lift.ncols()
                    ));
                }
                Ok(Self::Factorized {
                    factor,
                    dim,
                    phi_scale,
                    constrained_correction,
                    smoothing_factor,
                    gauge_lift: Some(lift),
                })
            }
            Self::Mixture { components, spread } => {
                if lift.ncols() != spread.nrows() {
                    return Err(format!(
                        "the coefficient gauge lifts {} active coordinates but the mixture is \
                         over {}",
                        lift.ncols(),
                        spread.nrows()
                    ));
                }
                let components = components
                    .into_iter()
                    .map(|component| component.with_gauge_lift(lift))
                    .collect::<Result<Vec<_>, String>>()?;
                Ok(Self::Mixture {
                    components,
                    spread: lift.dot(&spread),
                })
            }
        }
    }

    /// The number of coefficients it is the covariance of.
    pub fn nrows(&self) -> usize {
        match self {
            Self::Dense(covariance) => covariance.nrows(),
            Self::Factorized {
                dim, gauge_lift, ..
            } => gauge_lift.as_ref().map_or(*dim, |lift| lift.nrows()),
            Self::Mixture { spread, .. } => spread.nrows(),
        }
    }

    pub fn apply_columns(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, String> {
        if rhs.nrows() != self.nrows() {
            return Err(format!(
                "prediction covariance backend column mismatch: rhs has {} rows, expected {}",
                rhs.nrows(),
                self.nrows()
            ));
        }
        match self {
            Self::Dense(covariance) => Ok(covariance.dot(rhs)),
            Self::Factorized {
                factor,
                phi_scale,
                constrained_correction,
                smoothing_factor,
                gauge_lift,
                ..
            } => {
                // Through a gauge the right-hand side is carried to the active
                // coordinates, solved and corrected there, and lifted back.
                let active_rhs = gauge_lift.as_ref().map(|lift| lift.t().dot(rhs));
                let rhs_active = active_rhs.as_ref().unwrap_or(rhs);
                let mut solved = factor.solvemulti(rhs_active)?;
                if (*phi_scale - 1.0).abs() > 0.0 {
                    solved.mapv_inplace(|v| v * *phi_scale);
                }
                if let Some(smoothing) = smoothing_factor {
                    solved += &smoothing.dot(&smoothing.t().dot(rhs_active));
                }
                if let Some(correction) = constrained_correction {
                    let normal_rhs = correction.lift.t().dot(rhs_active);
                    let removed = correction
                        .lift
                        .dot(&correction.removed_normal_variance.dot(&normal_rhs));
                    solved -= &removed;
                }
                Ok(match gauge_lift {
                    Some(lift) => lift.dot(&solved),
                    None => solved,
                })
            }
            Self::Mixture { components, spread } => {
                let weight = 1.0 / components.len() as f64;
                let mut applied = spread.dot(&spread.t().dot(rhs));
                for component in components {
                    applied.scaled_add(weight, &component.apply_columns(rhs)?);
                }
                Ok(applied)
            }
        }
    }
}

/// Rows of a design as the coefficient gradient of its linear predictor, when the design's columns
/// are the coefficients from `start` on out of `width`.
pub(crate) fn block_gradient(
    design: &DesignMatrix,
    rows: Range<usize>,
    start: usize,
    width: usize,
) -> Result<Array2<f64>, EstimationError> {
    let block = design
        .try_row_chunk(rows)
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    if block.ncols() == width {
        return Ok(block);
    }
    let mut gradient = Array2::zeros((block.nrows(), width));
    gradient
        .slice_mut(s![.., start..start + block.ncols()])
        .assign(&block);
    Ok(gradient)
}

/// `G_a·V·G_bᵀ` at every row, for each covariance `V` of `covariances` and the `D` coefficient
/// gradients `gradients(rows)` returns, one row per prediction row.
///
/// Every variance is finite and non-negative. Where `V` is singular along a row its quadratic form
/// rounds to either side of zero, so a row with a negative one is read from a factor of `V`. That
/// refuses a `V` which is negative beyond its rounding: reading such a variance as zero would turn a
/// posterior mean into the plug-in.
pub fn rowwise_covariances<const D: usize>(
    covariances: &[&PredictionCovarianceBackend<'_>],
    n_rows: usize,
    gradients: impl Fn(Range<usize>) -> Result<[Array2<f64>; D], EstimationError> + Sync,
) -> Result<Vec<[[Array1<f64>; D]; D]>, EstimationError> {
    let Some(width) = covariances.first().map(|covariance| covariance.nrows()) else {
        return Ok(Vec::new());
    };
    let chunk = prediction_chunk_rows(width, D, n_rows);
    let factors: Vec<_> = covariances.iter().map(|_| OnceLock::new()).collect();
    let parts = (0..n_rows.div_ceil(chunk))
        .into_par_iter()
        .map(|part| {
            let rows = part * chunk..((part + 1) * chunk).min(n_rows);
            let blocks = gradients(rows.clone())?;
            let count = rows.len();
            let of = |block: usize| s![.., block * count..(block + 1) * count];
            let mut columns = Array2::zeros((width, D * count));
            for (index, block) in blocks.iter().enumerate() {
                if block.dim() != (count, width) {
                    return Err(EstimationError::InvalidInput(format!(
                        "a prediction gradient is {:?} for {count} rows of {width} coefficients",
                        block.dim()
                    )));
                }
                columns.slice_mut(of(index)).assign(&block.t());
            }
            covariances
                .iter()
                .zip(&factors)
                .map(|(covariance, factor)| {
                    let applied = covariance
                        .apply_columns(&columns)
                        .map_err(EstimationError::InvalidInput)?;
                    let product = |a: usize, b: usize| {
                        let mut sums = Array1::<f64>::zeros(count);
                        for (left, right) in columns
                            .slice(of(a))
                            .outer_iter()
                            .zip(applied.slice(of(b)).outer_iter())
                        {
                            Zip::from(&mut sums)
                                .and(left)
                                .and(right)
                                .for_each(|sum, &left, &right| *sum += left * right);
                        }
                        sums
                    };
                    let mut entries: [[Array1<f64>; D]; D] = from_fn(|a| {
                        from_fn(|b| {
                            if a == b {
                                product(a, a)
                            } else {
                                0.5 * (product(a, b) + product(b, a))
                            }
                        })
                    });
                    let negative: Vec<usize> = (0..count)
                        .filter(|&row| (0..D).any(|a| entries[a][a][row] < 0.0))
                        .collect();
                    if negative.is_empty() {
                        return Ok(entries);
                    }
                    let factor = factor
                        .get_or_init(|| {
                            let whole = covariance.apply_columns(&Array2::eye(width))?;
                            factorize_psd_covariance(&whole, "the coefficient covariance")
                        })
                        .as_ref()
                        .map_err(|error| EstimationError::InvalidInput(error.clone()))?;
                    let roots = blocks.each_ref().map(|block| block.dot(factor));
                    for row in negative {
                        for (a, left) in roots.iter().enumerate() {
                            for (b, right) in roots.iter().enumerate() {
                                entries[a][b][row] = left.row(row).dot(&right.row(row));
                            }
                        }
                    }
                    Ok(entries)
                })
                .collect::<Result<Vec<[[Array1<f64>; D]; D]>, EstimationError>>()
        })
        .collect::<Result<Vec<_>, EstimationError>>()?;
    let whole: Vec<[[Array1<f64>; D]; D]> = (0..covariances.len())
        .map(|index| {
            from_fn(|a| {
                from_fn(|b| {
                    parts
                        .iter()
                        .flat_map(|part| part[index][a][b].iter().copied())
                        .collect()
                })
            })
        })
        .collect();
    for (a, b, values) in whole
        .iter()
        .flat_map(|entries| (0..D * D).map(move |at| (at / D, at % D, &entries[at / D][at % D])))
    {
        if let Some((row, value)) = values
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "the projected prediction covariance[{a},{b}] at row {row} is {value}"
            )));
        }
    }
    Ok(whole)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::sparse::{SparseColMat, Triplet};
    use ndarray::array;

    fn sparse_design_from_dense(dense: &Array2<f64>) -> DesignMatrix {
        let mut triplets = Vec::<Triplet<usize, usize, f64>>::new();
        for i in 0..dense.nrows() {
            for j in 0..dense.ncols() {
                let value = dense[[i, j]];
                if value != 0.0 {
                    triplets.push(Triplet::new(i, j, value));
                }
            }
        }
        let sparse = SparseColMat::try_new_from_triplets(dense.nrows(), dense.ncols(), &triplets)
            .expect("assemble sparse design");
        DesignMatrix::Sparse(gam_linalg::matrix::SparseDesignMatrix::new(sparse))
    }

    /// Two gradients under two covariances over many chunks, against the quadratic forms written out.
    #[test]
    fn rowwise_covariances_match_the_direct_formula_for_many_chunks() {
        let (p, n) = (96usize, 1537usize);
        let near = Array2::from_shape_fn((p, p), |(i, j)| {
            if i == j {
                1.0 + (i as f64) * 0.001
            } else {
                0.0005 / (1.0 + i.abs_diff(j) as f64)
            }
        });
        let wide = near.mapv(|value| 3.0 * value);
        let first = Array2::from_shape_fn((n, p), |(i, j)| {
            ((i % 17) as f64 - 8.0) * 0.01 + ((j % 11) as f64) * 0.002
        });
        let second = Array2::from_shape_fn((n, p), |(i, j)| {
            ((i % 13) as f64) * 0.003 - ((j % 7) as f64) * 0.004
        });
        let backends = [&near, &wide].map(PredictionCovarianceBackend::from_dense);
        let found = rowwise_covariances(&[&backends[0], &backends[1]], n, |rows| {
            Ok([&first, &second].map(|g| g.slice(s![rows.clone(), ..]).to_owned()))
        })
        .expect("projected covariances");
        for (covariance, entries) in [&near, &wide].into_iter().zip(&found) {
            let forms = [&first, &second].map(|g| g.dot(covariance));
            for row in 0..n {
                for a in 0..2 {
                    for (b, right) in [&first, &second].into_iter().enumerate() {
                        let expected = forms[a].row(row).dot(&right.row(row));
                        assert!((entries[a][b][row] - expected).abs() <= 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn a_covariance_negative_along_a_row_is_refused() {
        let indefinite = array![[1.0, 0.0], [0.0, -1.0]];
        let backend = PredictionCovarianceBackend::from_dense(&indefinite);
        let refused = rowwise_covariances(&[&backend], 1, |_| Ok([array![[0.0, 1.0]]]));
        assert!(refused.is_err());
    }

    /// Along a row in the null space of a covariance the variance is zero, whichever sign the
    /// quadratic form rounds to.
    #[test]
    fn a_row_in_the_null_space_of_a_covariance_has_no_variance() {
        let direction = array![[0.7], [-1.3], [0.4]];
        let covariance = direction.dot(&direction.t());
        let null = Array2::from_shape_fn((500, 3), |(row, column)| {
            let (y, x) = (0.37 * row as f64).sin_cos();
            [x, y, (1.3 * y - 0.7 * x) / 0.4][column]
        });
        let forms = (&null.dot(&covariance) * &null).sum_axis(ndarray::Axis(1));
        assert!(forms.iter().any(|&form| form < 0.0), "no quadratic form rounds below zero");
        let backend = PredictionCovarianceBackend::from_dense(&covariance);
        let found = rowwise_covariances(&[&backend], null.nrows(), |rows| {
            Ok([null.slice(s![rows, ..]).to_owned()])
        })
        .expect("a singular covariance is a covariance");
        assert!(found[0][0][0].iter().all(|variance| (0.0..=1e-14).contains(variance)));
    }

    #[test]
    fn factorized_covariance_scaling_matches_independent_diagonal_inverse() {
        let rhs = array![[1.0, -3.0], [2.0, 5.0]];
        for phi in [0.0, -0.0, 1.0e-8, 0.25, 1.0, 2.5] {
            let backend = PredictionCovarianceBackend::from_factorized_hessian_scaled(
                SymmetricMatrix::Dense(array![[4.0, 0.0], [0.0, 9.0]]), phi).unwrap();
            let got = backend.apply_columns(&rhs).unwrap();
            for row in 0..2 { for col in 0..2 {
                let expected = phi * rhs[[row,col]] / [4.0,9.0][row];
                assert!((got[[row,col]]-expected).abs() <= 4.0*f64::EPSILON*expected.abs(),
                    "phi={phi}, row={row}, col={col}: {} vs {expected}", got[[row,col]]);
            }}
        }
    }

    #[test]
    fn factorized_backend_applies_a_zero_scale_and_refuses_an_invalid_one() {
        let precision = array![[4.0, 0.6], [0.6, 3.0]];
        let rhs = array![[1.0, -0.5], [0.2, 2.0]];
        // The exact-fit profiled Gaussian publishes `Vb = 0 * H^{-1}` on the
        // dense route; the factorized route must agree instead of returning
        // the unscaled `H^{-1}`.
        let zero = PredictionCovarianceBackend::from_factorized_hessian_scaled(
            SymmetricMatrix::Dense(precision.clone()),
            0.0,
        )
        .expect("a zero coefficient-covariance scale is valid");
        let columns = zero.apply_columns(&rhs).expect("covariance columns");
        assert!(columns.iter().all(|&v| v == 0.0), "{columns:?}");
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -f64::MIN_POSITIVE] {
            let refusal = PredictionCovarianceBackend::from_factorized_hessian_scaled(
                SymmetricMatrix::Dense(precision.clone()),
                bad,
            );
            assert!(
                refusal.is_err(),
                "an invalid coefficient-covariance scale {bad} must be refused"
            );
        }
    }

    #[test]
    fn constrained_factorized_backend_matches_the_persisted_dense_moment() {
        let precision = array![[4.0, 0.6, 0.1], [0.6, 3.0, -0.2], [0.1, -0.2, 2.5]];
        let phi = 1.7;
        let factor = SymmetricMatrix::Dense(precision.clone())
            .factorize(gam_linalg::roundoff::SymmetricAssembly::Mirrored)
            .expect("factorize ambient precision");
        let mut dense = factor
            .solvemulti(&Array2::eye(3))
            .expect("ambient covariance");
        dense *= phi;
        let correction = ConstrainedPosteriorCorrection {
            lift: array![[0.3, -0.1], [0.2, 0.25], [-0.05, 0.4]],
            removed_normal_variance: array![[0.8, 0.1], [0.1, 0.5]],
            normal_mean_shift: array![0.2, 0.1],
            rows: vec![0, 1],
            normal_upper_limits: vec![f64::INFINITY, f64::INFINITY],
        };
        correction.apply_to_covariance_in_place(&mut dense);
        let backend = PredictionCovarianceBackend::from_factorized_hessian_scaled_with_correction(
            SymmetricMatrix::Dense(precision),
            phi,
            Some(&correction),
        )
        .expect("factorized constrained covariance");
        let rhs = array![[1.0, -0.5], [0.2, 2.0], [-0.7, 0.3]];
        let actual = backend.apply_columns(&rhs).expect("covariance columns");
        let expected = dense.dot(&rhs);
        for (&left, &right) in actual.iter().zip(expected.iter()) {
            assert!((left - right).abs() <= 2e-12, "{left} != {right}");
        }
    }

    #[test]
    fn gauge_lifted_factorized_backend_applies_the_saved_coefficient_covariance_1561() {
        // A precision on 3 active coordinates behind a section that lifts to 5 saved
        // coefficients: saved coefficient 1 was dropped (a zero row), and saved
        // coefficient 4 mixes all three active coordinates.
        let precision = array![[4.0, 0.6, 0.1], [0.6, 3.0, -0.2], [0.1, -0.2, 2.5]];
        let phi = 1.7;
        let lift = array![
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, -0.25, 0.75]
        ];
        let correction = ConstrainedPosteriorCorrection {
            lift: array![[0.3, -0.1], [0.2, 0.25], [-0.05, 0.4]],
            removed_normal_variance: array![[0.8, 0.1], [0.1, 0.5]],
            normal_mean_shift: array![0.2, 0.1],
            rows: vec![0, 1],
            normal_upper_limits: vec![f64::INFINITY, f64::INFINITY],
        };
        let factor = SymmetricMatrix::Dense(precision.clone())
            .factorize(gam_linalg::roundoff::SymmetricAssembly::Mirrored)
            .expect("factorize active precision");
        let mut active_covariance = factor
            .solvemulti(&Array2::eye(3))
            .expect("active covariance");
        active_covariance *= phi;
        correction.apply_to_covariance_in_place(&mut active_covariance);
        let saved_covariance = lift.dot(&active_covariance).dot(&lift.t());

        let backend = PredictionCovarianceBackend::from_factorized_hessian_scaled_with_correction(
            SymmetricMatrix::Dense(precision.clone()),
            phi,
            Some(&correction),
        )
        .expect("factorized constrained covariance")
        .with_gauge_lift(&lift)
        .expect("a 5x3 section lifts a 3x3 precision");
        assert_eq!(backend.nrows(), 5);
        let rhs = array![[1.0, -0.5], [0.2, 2.0], [-0.7, 0.3], [0.4, 0.0], [-1.1, 0.6]];
        let actual = backend.apply_columns(&rhs).expect("saved covariance columns");
        let expected = saved_covariance.dot(&rhs);
        for (&left, &right) in actual.iter().zip(expected.iter()) {
            assert!((left - right).abs() <= 2e-12, "{left} != {right}");
        }
        assert!(
            actual.row(1).iter().all(|value| value.abs() <= 2e-12),
            "the dropped saved coefficient carries no covariance"
        );

        let narrow = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]];
        let refusal = PredictionCovarianceBackend::from_factorized_hessian_scaled(
            SymmetricMatrix::Dense(precision),
            phi,
        )
        .expect("factorized covariance")
        .with_gauge_lift(&narrow);
        assert!(
            refusal.is_err(),
            "a 5x2 section must not lift a 3x3 precision"
        );
        let dense = PredictionCovarianceBackend::from_dense(&saved_covariance);
        assert!(
            dense.with_gauge_lift(&lift).is_err(),
            "a dense saved covariance takes no gauge lift"
        );
    }

    #[test]
    fn block_gradient_places_sparse_rows_in_their_block() {
        let dense = array![[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [4.0, 0.0, 5.0]];
        let sparse = sparse_design_from_dense(&dense);
        let rows = dense.slice(s![1..3, ..]);
        assert_eq!(block_gradient(&sparse, 1..3, 0, 3).expect("rows"), rows);
        let padded = block_gradient(&sparse, 1..3, 1, 5).expect("padded rows");
        assert_eq!(padded.slice(s![.., 1..4]), rows);
        assert_eq!(padded.sum(), rows.sum());
    }
}
