use super::*;

/// The null space and the power of a Duchon spline of `d` variables for which nobody gives a power:
/// lines and `s = (d − 1)/2`. With `m = p + s = 2 + (d−1)/2` the kernel `r^{2m−d}` is `r³` for
/// every `d`, and never has a logarithm.
///
/// The formula, the command line and Python ask for it. A `spec.power` counts as it stands: 0 is
/// `s = 0`, in an even `d` the kernel `r²·ln r` of a thin plate.
pub fn duchon_cubic_default(dim: usize) -> (DuchonNullspaceOrder, f64) {
    (DuchonNullspaceOrder::Linear, (dim as f64 - 1.0) / 2.0)
}

impl DuchonKernel {
    /// The bending energy `Ω = α²·ZᵀKZ` in the coefficients of the kernel columns: the squared norm
    /// of the native space, as in mgcv's `bs="ds"`.
    ///
    /// Its exact spectrum is not negative, because the density of the kernel is not. A matrix with
    /// a negative eigenvalue beyond rounding comes from kernel values without digits, and is refused
    /// (#1424).
    pub(crate) fn bending_penalty(&self, z: &Array2<f64>) -> Result<Array2<f64>, BasisError> {
        let bending = fast_ab(&fast_atb(z, &self.between_centers_reduced()?), z);
        let bending = symmetrize(&(bending * (self.chart.scale * self.chart.scale)));
        // The rotation of the columns drops a mode that is not positive, so it would hide such a
        // matrix. A Cholesky factor of the matrix lifted by less than the tolerance shows that there
        // is none, for a small part of the price of the spectrum. The spectrum decides where there
        // is no factor.
        let largest = bending.diag().iter().copied().fold(0.0_f64, f64::max);
        let mut lifted = bending.clone();
        lifted
            .diag_mut()
            .mapv_inplace(|value| value + SPECTRAL_NOISE_RELATIVE_TOLERANCE * largest);
        if gam_linalg::faer_ndarray::FaerCholesky::cholesky(&lifted, Side::Lower).is_err() {
            duchon_curvature_factor(&bending, bending.nrows())?;
        }
        Ok(bending)
    }
}

/// `A` with `AᵀA = Ω` for the bending energy `omega` ([`DuchonKernel::bending_penalty`]),
/// whose small eigenvalues are lifted to [`duchon_range_floor`].
///
/// Without the lift the least curved kernel columns of an ill-conditioned `Ω` count as free, no
/// strength shrinks them, and the smooth cannot become a plane (#1815). The floor is read at
/// `embedded_penalty_dim`, the dimension in which the rank of the finished penalty is counted.
///
/// A negative eigenvalue is rounding up to [`spectral_noise_tolerance`]. A larger one says that the
/// values of the kernel do not come from its density any more, and is refused: a lift would make up
/// another penalty (#1424).
pub(crate) fn duchon_curvature_factor(
    omega: &Array2<f64>,
    embedded_penalty_dim: usize,
) -> Result<Array2<f64>, BasisError> {
    let columns = omega.nrows();
    if columns == 0 {
        return Ok(Array2::zeros((0, 0)));
    }
    let (values, vectors) =
        FaerEigh::eigh(&symmetrize(omega), Side::Lower).map_err(BasisError::LinalgError)?;
    let least = values.iter().copied().fold(f64::INFINITY, f64::min);
    let largest = values.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let tolerance = spectral_noise_tolerance(&values);
    if least < -tolerance {
        // The search over a length scale steps back from this error, and ends at any other (#2735).
        return Err(BasisError::IndefinitePenalty {
            context: "Duchon constrained bending penalty".to_string(),
            min_eigenvalue: least,
            tolerance,
            guidance: format!(
                "The largest eigenvalue is {largest:.6e}. The density of the kernel is not \
                 negative, so its values have lost their digits at these centers."
            ),
        });
    }
    if largest == 0.0 {
        return Ok(Array2::zeros((0, columns)));
    }
    let floor = duchon_range_floor(embedded_penalty_dim.max(columns), &values);
    let mut factor = vectors.reversed_axes();
    for (mut row, value) in factor.rows_mut().into_iter().zip(&values) {
        row *= value.max(floor).sqrt();
    }
    Ok(factor)
}

/// The free functions of the curvature of a Duchon spline, in the coefficients of its penalties
/// (#2445).
///
/// The curvature is 0 on all of the polynomials, by theory. A rank would have to find that among
/// eigenvalues that are lifted only just above rounding ([`duchon_range_floor`]). In the
/// coefficients `(kernel | polynomials)` these are the last `poly_cols`. After a transform
/// `T` they are the null space of the rows of `T` for the kernel, whose rank is clear, as `T` is
/// orthonormal.
///
/// The constant belongs to it too. `T` takes it out where there is an intercept, and the slopes
/// alone would in general have nothing in common with `T`.
pub(crate) fn duchon_structural_trend_null_frame(
    kernel_cols: usize,
    total_cols: usize,
    outer_identifiability: Option<&Array2<f64>>,
) -> Result<Array2<f64>, BasisError> {
    let poly_cols = total_cols.saturating_sub(kernel_cols);
    match outer_identifiability {
        None => {
            let mut frame = Array2::<f64>::zeros((total_cols, poly_cols));
            for column in 0..poly_cols {
                frame[[kernel_cols + column, column]] = 1.0;
            }
            Ok(frame)
        }
        Some(transform) => {
            if transform.nrows() != total_cols {
                crate::bail_dim_basis!(
                    "Duchon structural null frame: identifiability transform has {} rows \
                     but the pre-identifiability frame has {total_cols} columns",
                    transform.nrows()
                );
            }
            let kernel_rows_t = transform.slice(s![..kernel_cols, ..]).t().to_owned();
            let (frame, _rank) =
                gam_linalg::faer_ndarray::rrqr_nullspace_basis(&kernel_rows_t)
                    .map_err(BasisError::LinalgError)?;
            Ok(frame)
        }
    }
}

/// How the kernel at the centers becomes the native penalties. The penalties and their derivatives
/// go through the same steps.
struct NativePenaltyChart<'a> {
    /// Spans the kernel coefficients orthogonal to the polynomials at the centers.
    z: &'a Array2<f64>,
    /// The polynomials at the centers, around the mean of the centers.
    polynomials: Array2<f64>,
    identifiability: Option<&'a Array2<f64>>,
}

impl<'a> NativePenaltyChart<'a> {
    fn new(
        kernel: &DuchonKernel,
        z: &'a Array2<f64>,
        identifiability: Option<&'a Array2<f64>>,
    ) -> Self {
        Self { z, polynomials: kernel.polynomials(kernel.centers.view()), identifiability }
    }

    /// Kernel columns and polynomials, before the identifiability transform.
    fn columns(&self) -> usize {
        self.z.ncols() + self.polynomials.ncols()
    }

    /// The polynomials other than the constant, which every penalty leaves free.
    fn slopes(&self) -> std::ops::Range<usize> {
        self.z.ncols() + 1..self.columns()
    }

    /// The penalty with this curvature on the kernel columns. It leaves the polynomials free.
    fn primary(&self, curvature: &Array2<f64>) -> Array2<f64> {
        let (kernel, columns) = (self.z.ncols(), self.columns());
        let mut penalty = Array2::<f64>::zeros((columns, columns));
        penalty.slice_mut(s![..kernel, ..kernel]).assign(curvature);
        project_penalty_matrix(&penalty, self.identifiability)
    }

    /// [`Self::primary`] with the curvature `AᵀA` of the factor `A`. The polynomials are declared
    /// free, and the ridge of the null space is rebuilt on this frame (#2445).
    fn primary_of_factor(&self, curvature: &Array2<f64>) -> Result<PenaltyCandidate, BasisError> {
        let (modes, kernel) = curvature.dim();
        let mut factor = Array2::<f64>::zeros((modes, self.columns()));
        factor.slice_mut(s![.., ..kernel]).assign(curvature);
        let mut primary = self.penalty_of_factor(factor, PenaltySource::Primary)?;
        primary.matrix = primary.matrix.with_structural_null_frame(
            duchon_structural_trend_null_frame(kernel, self.columns(), self.identifiability)?,
            "Duchon primary structural null declaration",
        )?;
        Ok(primary)
    }

    /// The energy of the slopes at the centers, `N(NᵀGN)Nᵀ` for the Gram `G` of all columns there,
    /// where `N` spans the slopes. The projector `GN(NᵀGN)⁻¹NᵀG` would penalize the constant too
    /// (#2372). It does not depend on the kernel, so a length scale does not move it.
    fn trend(&self) -> Result<PenaltyCandidate, BasisError> {
        let slopes = self.polynomials.slice(s![.., 1..]).to_owned();
        let energy = ConstructiveQuadratic::try_from_dense_psd(fast_ata(&slopes), "Duchon trend")?;
        let mut factor = Array2::<f64>::zeros((energy.factor().nrows(), self.columns()));
        factor.slice_mut(s![.., self.slopes()]).assign(energy.factor());
        self.penalty_of_factor(factor, PenaltySource::DoublePenaltyNullspace)
    }

    /// The normalized penalty `AᵀA`. The identifiability transform goes onto the factor `A`, so
    /// nothing is decomposed again, and it comes last: a frame chosen after it is another functional
    /// and can keep a penalty that the collection of all terms eliminates (#2433).
    fn penalty_of_factor(
        &self,
        factor: Array2<f64>,
        source: PenaltySource,
    ) -> Result<PenaltyCandidate, BasisError> {
        let factor = match self.identifiability {
            Some(transform) => fast_ab(&factor, transform),
            None => factor,
        };
        let quadratic = ConstructiveQuadratic::from_energy_factor(factor, "Duchon penalty")?;
        normalize_constructive_penalty_candidate(quadratic, source)
    }
}

/// The penalties of the kernel and of the polynomials' slopes. `bending` is the curvature `Ω` of the
/// kernel columns `z` when it is known already.
pub(crate) fn duchon_native_penalty_candidates(
    kernel: &DuchonKernel,
    z: &Array2<f64>,
    outer_identifiability: Option<&Array2<f64>>,
    bending: Option<&Array2<f64>>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let omega = match bending {
        Some(bending) if bending.dim() != (z.ncols(), z.ncols()) => {
            crate::bail_dim_basis!(
                "Duchon reduced spectral curvature has shape {:?}; expected ({1}, {1})",
                bending.dim(),
                z.ncols()
            );
        }
        Some(bending) => bending.clone(),
        None => kernel.bending_penalty(z)?,
    };
    let chart = NativePenaltyChart::new(kernel, z, outer_identifiability);
    let curvature = duchon_curvature_factor(&omega, chart.columns())?;
    let mut out = vec![chart.primary_of_factor(&curvature)?];
    if !chart.slopes().is_empty() {
        out.push(chart.trend()?);
    }
    // A frozen chart can have taken the last free direction of the primary penalty. The ridge
    // then goes here as it did in the fit (#2433).
    if outer_identifiability.is_some() {
        rebuild_null_ridges(&mut out)?;
    }
    Ok(out)
}

/// The sources of some penalties, with their first and their second derivatives.
pub(crate) type PenaltyDerivatives = (Vec<PenaltySource>, Vec<Array2<f64>>, Vec<Array2<f64>>);

/// The derivatives of the penalties that [`duchon_native_penalty_candidates`] makes and the filter
/// keeps, for each of `directions`.
///
/// All directions share the radial jets between the centers, which cost the most.
pub(crate) fn build_duchon_native_penalty_psi_derivatives_in_directions(
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    identifiability_transform: Option<&Array2<f64>>,
    directions: &[DuchonPsiDirection],
) -> Result<Vec<PenaltyDerivatives>, BasisError> {
    let (duchon, blended) = DuchonKernel::in_search(centers, spec)?;
    let exponent = blended.scaling_exponent();
    let count = centers.nrows();
    // The kernel columns of the design are rotated, so those of the penalty are too (#1355).
    let z = duchon_frozen_radial_chart(
        duchon_side_conditions(centers, spec.nullspace_order)?,
        spec,
        "native penalty",
    )?;
    let zero = Array2::<f64>::zeros((count, count));
    let mut kernel = zero.clone();
    let mut kernel_derivatives = vec![[zero.clone(), zero]; directions.len()];
    for i in 0..count {
        for j in i..count {
            let r = duchon.distance(centers.row(i), centers.row(j));
            let shares = duchon_axis_shares(&duchon.squared_steps(i, j), r);
            let jets = blended.jets(r)?;
            kernel[[i, j]] = jets.phi;
            kernel[[j, i]] = jets.phi;
            for (&direction, [first, second]) in directions.iter().zip(&mut kernel_derivatives) {
                let radial = [jets.phi, jets.phi_r, jets.phi_rr];
                let (slope, bend) =
                    duchon_direction_derivatives(direction, radial, exponent, r, &shares);
                first[[i, j]] = slope;
                first[[j, i]] = slope;
                second[[i, j]] = bend;
                second[[j, i]] = bend;
            }
        }
    }

    let kept = filter_penalty_candidates(duchon_native_penalty_candidates(
        &duchon,
        &z,
        identifiability_transform,
        None,
    )?)?
    .active;
    let chart = NativePenaltyChart::new(&duchon, &z, identifiability_transform);
    let kernel_gauge = gam_problem::Gauge::from_block_transforms(&[z.clone()]);
    let squared_amplification = duchon.chart.scale * duchon.chart.scale;
    let curvature = |kernel: &Array2<f64>| {
        kernel_gauge.restrict_penalty(kernel).mapv(|value| value * squared_amplification)
    };
    let kernel_curvature = curvature(&kernel);

    kernel_derivatives
        .iter()
        .map(|[first, second]| {
            // The smallest eigenvalues are lifted to a multiple of the largest one (#1815), so they
            // move with that one. Their own derivatives would overstate the slope by about 60%.
            let floored = duchon_range_floor_curvature_psi_jet(
                &kernel_curvature,
                &curvature(first),
                &curvature(second),
                chart.columns(),
            )?;
            let (_, primary_first, primary_second, _) = normalize_penaltywith_psi_derivatives(
                &chart.primary(&floored.value),
                &chart.primary(&floored.first),
                &chart.primary(&floored.second),
            );
            // The trend's penalty holds the polynomials alone, and the null space it is rebuilt on is
            // declared, not found by a rank test (#2445). Neither moves with the kernel.
            let still = Array2::<f64>::zeros(primary_first.raw_dim());

            let mut derivatives = PenaltyDerivatives::default();
            for penalty in &kept {
                let source = &penalty.info.source;
                let (first, second) = match source {
                    PenaltySource::Primary => (&primary_first, &primary_second),
                    PenaltySource::DoublePenaltyNullspace => (&still, &still),
                    other => crate::bail_invalid_basis!(
                        "unexpected Duchon native penalty source in derivative path: {other:?}"
                    ),
                };
                derivatives.0.push(source.clone());
                derivatives.1.push(first.clone());
                derivatives.2.push(second.clone());
            }
            Ok(derivatives)
        })
        .collect()
}

/// For each center this many points of the data's support carry the penalties on values and slopes.
/// They are spread evenly, whatever the density of the rows, and enough to see what the columns do
/// between the centers.
pub(crate) const DUCHON_COLLOCATION_OVERSAMPLE: usize = 3;

/// The penalties on the values and the slopes of a Duchon spline without a length scale:
///   * `mass = Σ(f − f̄)²`, which leaves the mean free,
///   * `tension = Σ‖∇f‖²`, or `per_axis` one `Σ(∂f/∂x_a)²` for each, so that an axis without a
///     signal gets flat by itself. A kernel that has no slope at its center has none.
///
/// The sums run over `points` and not over the centers alone, where they would miss what the
/// columns do in between and explode. An integral over all of space does not exist: the kernel
/// `r^β` with `β = 4(p + s) − 2q − d` is positive on `Z` only if `β < 2p`, a derivative of order `q`
/// at a center needs `β > d`, and convergence far away needs `d > 4p − 2q`. Together `p < q`, and
/// here `q ≤ 1 ≤ p`.
pub(crate) fn duchon_operator_penalty_candidates(
    kernel: &DuchonKernel,
    points: ArrayView2<'_, f64>,
    z: &Array2<f64>,
    identifiability_transform: Option<&Array2<f64>>,
    per_axis: bool,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let of_the_term = |columns: Array2<f64>| match identifiability_transform {
        Some(transform) => fast_ab(&columns, transform),
        None => columns,
    };
    let sum_of_squares = |factor: Array2<f64>, source: PenaltySource| {
        let quadratic = ConstructiveQuadratic::from_energy_factor(factor, "Duchon operator")?;
        normalize_constructive_penalty_candidate(quadratic, source)
    };
    let values = of_the_term(kernel.design(points, z)?);
    let mut candidates =
        vec![sum_of_squares(centered_columns(&values), PenaltySource::OperatorMass)?];
    if let Some(slopes) = kernel.slopes(points, z)?.map(of_the_term) {
        if per_axis {
            for axis in 0..points.ncols() {
                candidates.push(duchon_axis_relevance_candidate(&slopes, points.ncols(), axis)?);
            }
        } else {
            candidates.push(sum_of_squares(slopes, PenaltySource::OperatorTension)?);
        }
    }
    Ok(candidates)
}

/// `Σ(∂f/∂x_a)²` for one axis, whose rows in `slopes` are `a, a + dim, a + 2·dim, …`.
///
/// It is made of those rows and not of their Gram matrix. `ConstructiveQuadratic::try_from_dense_psd`
/// drops the modes of a Gram matrix below a part of the largest, and their number changed with the
/// length scale: at 0.4% less it was 483 and not 484, and the fit refused the step (#2735).
fn duchon_axis_relevance_candidate(
    slopes: &Array2<f64>,
    dim: usize,
    axis: usize,
) -> Result<PenaltyCandidate, BasisError> {
    let along = slopes.slice(s![axis..; dim, ..]).to_owned();
    normalize_constructive_penalty_candidate(
        ConstructiveQuadratic::from_energy_factor(
            along,
            "Duchon operator per-axis relevance penalty",
        )?,
        PenaltySource::OperatorRelevance { axis },
    )
}

#[cfg(test)]
mod axis_relevance_factor_rank_2735_tests {
    use super::*;
    use ndarray::Array2;

    /// The rank of the penalty on one axis at three length scales, where a count on its matrix once
    /// changed (#2735).
    ///
    /// In the fit that failed, an eigenvalue at the end of 484 was 5.057e-8, 5.013e-8 and 4.958e-8
    /// of the largest at ℓ = 1.0004, 0.9970 and 0.9929. A cutoff at `500·1e-10` kept 484, 484 and
    /// 483 of them, and all steps to that side were refused. Here
    /// `D = U·Σ·Vᵀ` has 500 columns and eight modes, the last with these three ratios. The rank has
    /// to be 8 each time, and the old cutoff has to give 8, 8, 7, or this test could not have seen
    /// the fault.
    #[test]
    fn axis_relevance_rank_is_continuous_across_the_seed0_length_scales_2735() {
        let rows_per_axis = 12usize;
        let columns = 500usize;
        let steady_ratios: [f64; 7] = [1.0, 0.25, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6];
        let crossing: [(f64, f64); 3] =
            [(1.0004, 5.057e-8), (0.9970, 5.013e-8), (0.9929, 4.958e-8)];
        // The incident's cutoff, relative to λ_max: `dim · 1e-10`.
        let incident_cutoff = columns as f64 * 1e-10;
        // Householder reflections, so neither the factor nor its Gram is
        // diagonal: U acts on the rows and V on the columns.
        let householder = |n: usize, slope: f64| {
            let v: Vec<f64> = (0..n).map(|i| 1.0 + slope * i as f64).collect();
            let v_norm_sq: f64 = v.iter().map(|x| x * x).sum();
            Array2::from_shape_fn((n, n), |(i, j)| {
                let identity = if i == j { 1.0 } else { 0.0 };
                identity - 2.0 * v[i] * v[j] / v_norm_sq
            })
        };
        let u = householder(rows_per_axis, 0.37);
        let v = householder(columns, 0.011);

        let mut shipped_ranks = Vec::new();
        let mut incident_ranks = Vec::new();
        for (length_scale, ratio) in crossing {
            let mut sigma_sq = steady_ratios.to_vec();
            sigma_sq.push(ratio);
            let mut factor = Array2::<f64>::zeros((rows_per_axis, columns));
            for (mode, &s2) in sigma_sq.iter().enumerate() {
                let sigma = s2.sqrt();
                for row in 0..rows_per_axis {
                    for col in 0..columns {
                        factor[[row, col]] += u[[row, mode]] * sigma * v[[col, mode]];
                    }
                }
            }
            // Axis 1 of a 2-axis D1 owns the odd rows.
            let mut d1 = Array2::<f64>::zeros((2 * rows_per_axis, columns));
            for row in 0..rows_per_axis {
                d1[[2 * row, row]] = 1.0;
                d1.row_mut(2 * row + 1).assign(&factor.row(row));
            }

            let factor_rank = gam_linalg::roundoff::factor_rank_partition(&factor, 0.0)
                .expect("factor SVD")
                .rank;
            assert_eq!(
                factor_rank,
                sigma_sq.len(),
                "ℓ = {length_scale}: the fixture's factor must resolve every mode"
            );
            let candidate =
                duchon_axis_relevance_candidate(&d1, 2, 1).expect("relevance candidate");
            assert_eq!(candidate.source, PenaltySource::OperatorRelevance { axis: 1 });
            let shipped = analyze_penalty_block(candidate.matrix.dense())
                .expect("shipped block spectrum")
                .eigenvalues
                .to_vec();
            let shipped_rank = gam_linalg::roundoff::resolved_eigenvalue_count(&shipped, 0.0);
            assert_eq!(
                shipped_rank, factor_rank,
                "ℓ = {length_scale}, axis 1: the shipped relevance block resolves \
                 {shipped_rank} modes but its collocation factor resolves {factor_rank}"
            );
            let gram_frobenius = stable_euclidean_norm(fast_ata(&factor).iter().copied());
            assert!(
                (candidate.normalization_scale - gram_frobenius).abs()
                    <= gam_linalg::roundoff::accumulation_band(columns * columns, gram_frobenius),
                "ℓ = {length_scale}: the block is normalized by its own Gram's Frobenius norm: \
                 {} vs {gram_frobenius}",
                candidate.normalization_scale
            );
            let gram_spectrum = analyze_penalty_block(&symmetrize(&fast_ata(&factor)))
                .expect("Gram spectrum")
                .eigenvalues
                .to_vec();
            let top = gram_spectrum.iter().copied().fold(0.0_f64, f64::max);
            incident_ranks.push(
                gram_spectrum
                    .iter()
                    .filter(|&&value| value > incident_cutoff * top)
                    .count(),
            );
            shipped_ranks.push(shipped_rank);
        }
        assert_eq!(
            incident_ranks,
            vec![8, 8, 7],
            "control: the incident's `dim·1e-10` cutoff must split the three builds, or this \
             fixture could not have caught the flip"
        );
        assert!(
            shipped_ranks.windows(2).all(|pair| pair[0] == pair[1]),
            "the axis-1 relevance rank must be the same at ℓ = 1.0004, 0.9970 and 0.9929: \
             {shipped_ranks:?}"
        );
    }
}

#[cfg(test)]
mod native_penalty_tests {
    use super::*;
    use ndarray::{Array2, array};

    /// The curvature is 0 on the polynomials, to the last bit, and the penalty of the trend charges
    /// all of them but the constant. A slope that is a copy of another term's column is determined
    /// by that alone (gam#1816).
    ///
    /// The curvature once had a ridge of `√ε` on the slopes. The criterion counts them as free and
    /// left it out, its slope in the length scale did not, and the two had opposite signs (#2461).
    #[test]
    fn the_curvature_leaves_the_slopes_to_the_penalty_of_the_trend_gam1816() {
        let centers = array![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.2],
            [0.2, 0.7],
        ];
        let order = DuchonNullspaceOrder::Linear;
        let z = duchon_side_conditions(centers.view(), order).expect("side conditions");
        let kernel =
            DuchonKernel::new(centers.view(), None, 0.0, order, None).expect("the kernel");
        let penalties =
            duchon_native_penalty_candidates(&kernel, &z, None, None).expect("the penalties");
        let [curvature, trend] = &penalties[..] else {
            panic!("{} penalties", penalties.len());
        };
        assert!(curvature.matrix.slice(s![.., z.ncols()..]).iter().all(|&value| value == 0.0));
        let both = curvature.matrix.dense() + trend.matrix.dense();
        let spectrum = analyze_penalty_block(&both).expect("a spectrum");
        assert_eq!((spectrum.rank, spectrum.nullity), (z.ncols() + 2, 1));
    }

    /// Which penalties a spline has does not depend on its length scale: the one on the trend is
    /// there however badly the kernel between the centers is conditioned. A search over the length
    /// scale needs the same penalties at every trial (#2433, #2445).
    #[test]
    fn a_built_spline_has_the_same_penalties_at_every_length_scale_2445() {
        let data = Array2::from_shape_fn((80, 1), |(row, _)| row as f64 / 79.0);
        let spec = DuchonBasisSpec {
            radial_reparam: None,
            periodic: None,
            center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
            length_scale: Some(MaternLengthScale::fixed(1.0)),
            power: 1.0,
            nullspace_order: DuchonNullspaceOrder::Linear,
            identifiability: SpatialIdentifiability::default(),
            aniso_log_scales: None,
            operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
            boundary: OneDimensionalBoundary::Open,
        };
        let spec = build_duchon_basis(data.view(), &spec).expect("the spline").spec;
        let (order, chart) = (spec.nullspace_order, spec.identifiability.chart());
        let centers = spec.center_strategy.centers().expect("its centers").view();
        let free = duchon_side_conditions(centers, order).expect("the side conditions");
        let z = duchon_frozen_radial_chart(free, &spec, "test").expect("the kernel columns");
        let sources = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0].map(|length_scale| {
            let kernel = DuchonKernel::new(centers, Some(length_scale), spec.power, order, None)
                .expect("the kernel");
            let penalties = duchon_native_penalty_candidates(&kernel, &z, chart, None)
                .and_then(filter_penalty_candidates)
                .expect("the penalties");
            penalties.active.into_iter().map(|penalty| penalty.info.source).collect::<Vec<_>>()
        });
        assert!(sources[0].contains(&PenaltySource::DoublePenaltyNullspace), "{sources:?}");
        assert!(sources.iter().all(|found| *found == sources[0]), "{sources:?}");
    }

    /// gam#2372: the Duchon trend block is the COMPLEMENTARY metric ridge
    /// `R = N(NᵀGN)Nᵀ`, not the metric projector `GN(NᵀGN)⁻¹NᵀG`. The two agree
    /// on how they weight the trend directions (both carry `NᵀGN`, the center
    /// FUNCTION metric restricted to the structural trends — this is what makes
    /// the block covariant under a center-chart reparameterization rather than a
    /// Euclidean coefficient shrinkage `NNᵀ`), but only the ridge has range
    /// exactly `span(N)`, so it annihilates the constant and the kernel block
    /// and keeps `null(Σ λ_k S_k) = span{1}`. The projector's range `span(GN)`
    /// leaks onto the constant. This test pins the ridge identity and the
    /// constant-annihilation property, and still discriminates against a
    /// Euclidean selector (for which `NᵀGN` would be the identity).
    #[test]
    fn native_trend_ridge_acts_as_center_function_metric_on_structural_trends() {
        let centers = array![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.2],
            [0.2, 0.7],
        ];
        let order = DuchonNullspaceOrder::Linear;
        let z = duchon_side_conditions(centers.view(), order)
            .expect("kernel constraint nullspace");
        let n_kernel = z.ncols();
        let kernel =
            DuchonKernel::new(centers.view(), None, 0.0, order, None).expect("the kernel");
        let candidates =
            duchon_native_penalty_candidates(&kernel, &z, None, None)
                .expect("native Duchon penalties");
        let ridge = candidates
            .iter()
            .find(|candidate| matches!(candidate.source, PenaltySource::DoublePenaltyNullspace))
            .expect("affine Duchon basis must emit a trend ridge");
        let ridge = ridge.matrix.dense() * ridge.normalization_scale;

        let center_kernel = kernel.between_centers().expect("center kernel");
        let center_kernel_design =
            fast_ab(&center_kernel, &z).mapv(|value| value * kernel.chart.scale);
        let centered = from_mean_of(centers.view(), centers.view());
        let poly = polynomial_block_from_order(centered.view(), order);
        let mut center_design = Array2::<f64>::zeros((centers.nrows(), n_kernel + poly.ncols()));
        center_design
            .slice_mut(s![.., 0..n_kernel])
            .assign(&center_kernel_design);
        center_design.slice_mut(s![.., n_kernel..]).assign(&poly);
        let gram = symmetrize(&fast_ata(&center_design));
        let mut trend_frame = Array2::<f64>::zeros((center_design.ncols(), poly.ncols() - 1));
        for column in 1..poly.ncols() {
            trend_frame[[n_kernel + column, column - 1]] = 1.0;
        }

        // (1) The shipped block is exactly the complementary metric ridge
        // `R = N(NᵀGN)Nᵀ`.
        let trend_metric = trend_frame.t().dot(&gram).dot(&trend_frame);
        let reference = symmetrize(&fast_abt(
            &fast_ab(&trend_frame, &trend_metric),
            &trend_frame,
        ));
        let ridge_scale = reference
            .iter()
            .map(|value| value.abs())
            .fold(1.0_f64, f64::max);
        let ridge_err = (&ridge - &reference)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            ridge_err <= 2.0e-11 * ridge_scale,
            "Duchon trend ridge must equal N(NᵀGN)Nᵀ; error={ridge_err:.3e}, scale={ridge_scale:.3e}"
        );

        // (2) The ridge annihilates the constant (n_kernel is the constant poly
        // column) and the entire kernel block — range = span(trend frame), so
        // `null(Σ λ_k S_k) = span{1}` holds (gam#2372).
        for probe_col in 0..=n_kernel {
            let mut v = Array1::<f64>::zeros(center_design.ncols());
            v[probe_col] = 1.0;
            let rv_norm = ridge.dot(&v).iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!(
                rv_norm <= 2.0e-11 * ridge_scale,
                "trend ridge must annihilate column {probe_col} (constant/kernel); ||Rv||={rv_norm:.3e}"
            );
        }

        // (3) The metric is the genuine center FUNCTION metric on trends, not a
        // Euclidean coefficient selector: `NᵀGN` is materially off-identity.
        let identity = Array2::<f64>::eye(trend_metric.nrows());
        let metric_gap = (&trend_metric - &identity)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            metric_gap > 1e-3,
            "trend metric NᵀGN must be non-Euclidean (guards against coefficient shrinkage); gap={metric_gap:.3e}"
        );
    }
}

#[cfg(test)]
mod hybrid_high_dim_psd_tests {
    //! Regression tests for gam#1424: the high-dimensional hybrid
    //! (Duchon–Matérn) constrained bending penalty must be positive
    //! semidefinite. Before the fix, the kernel was assembled from an
    //! alternating partial-fraction sum whose individually-huge polyharmonic /
    //! Matérn blocks cancelled to the float noise floor; for d=16, p=2, s=7 the
    //! constrained spectrum was λ_min ≈ −0.264 after normalization. The
    //! single integral of `DuchonHybridEvaluator` has no such cancellation.
    use super::*;
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    use ndarray::Array2;

    /// Deterministic pseudo-random centers in `[-1, 1]^d` (no RNG dependency in
    /// the core crate). A 64-bit SplitMix-style generator seeded from `(d, k)`.
    fn deterministic_centers(d: usize, k: usize) -> Array2<f64> {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15u64
            .wrapping_mul(d as u64 + 1)
            .wrapping_add(k as u64);
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            // Map to (−1, 1).
            (z as f64 / u64::MAX as f64) * 2.0 - 1.0
        };
        let mut c = Array2::<f64>::zeros((k, d));
        for i in 0..k {
            for j in 0..d {
                c[[i, j]] = next();
            }
        }
        c
    }

    /// Constrained bending-penalty spectrum λ_min for a hybrid Duchon smooth at
    /// the resolved (p, s) for the given dimension. Mirrors the construction in
    /// `duchon_native_penalty_candidates` (Z = null(Pᵀ), Ω = α²·ZᵀK_CC Z) but
    /// stops at the eigenvalues so the test can assert PSD-ness directly.
    fn hybrid_constrained_lambda_min(d: usize, s_order: usize) -> f64 {
        let centers = deterministic_centers(d, 4 * d);
        let nullspace = DuchonNullspaceOrder::Linear; // m = 2 ⇒ p = 2.
        let poly_block = polynomial_block_from_order(centers.view(), nullspace);
        let z = kernel_constraint_nullspace_from_matrix(poly_block.view())
            .expect("kernel null-space basis must build");
        let omega = DuchonKernel::new(centers.view(), Some(1.0), s_order as f64, nullspace, None)
            .and_then(|kernel| kernel.bending_penalty(&z))
            .expect("hybrid constrained bending penalty must build and pass the PSD check");
        let sym = symmetrize(&omega);
        let (evals, _) = FaerEigh::eigh(&sym, Side::Lower).expect("eigh");
        let max_abs = evals.iter().copied().fold(0.0_f64, |a, v| a.max(v.abs()));
        let lambda_min = evals.iter().copied().fold(f64::INFINITY, f64::min);
        // Report in spectral (scale-relative) units so the assertion is
        // invariant to the penalty's overall magnitude.
        lambda_min / max_abs.max(f64::MIN_POSITIVE)
    }

    #[test]
    fn hybrid_d16_m2_s7_constrained_spectrum_is_psd_gam1424() {
        // The exact spectral density ρ^{-2p}(κ²+ρ²)^{-s} is nonnegative, so the
        // constrained Gram is PSD in exact arithmetic. Before gam#1424 the
        // partial-fraction kernel evaluation lost every significant digit here
        // and the normalized λ_min was ≈ −0.264. The stable single-integral
        // kernel keeps λ_min at the float noise floor. The bar is the noise
        // convention — "is this negative eigenvalue roundoff?" — read through
        // its own predicate at a unit spectrum, since `lambda_min_rel` is
        // already scale-relative. It used to restate the RANK constant's
        // arithmetic, which is a different question with the opposite safety
        // direction and would have dragged this refusal along with any move of
        // the rank cutoff (gam#4057); the two constants are equal today, so the
        // bar itself is unchanged. Do NOT weaken it.
        let d = 16;
        let n = 4 * d; // penalty dimension upper bound (kernel coeff frame).
        let tol = spectral_noise_tolerance(&Array1::from_elem(n, 1.0));
        let lambda_min_rel = hybrid_constrained_lambda_min(d, 7);
        assert!(
            lambda_min_rel >= -tol,
            "d=16, m=2, s=7 hybrid constrained spectrum not PSD: \
             λ_min/λ_max = {lambda_min_rel:.6e} (tol = −{tol:.6e}) (gam#1424)"
        );
    }

    #[test]
    fn hybrid_other_high_dims_constrained_spectrum_is_psd_gam1424() {
        // A spread of high-d hybrid orders that also lost positive-definiteness
        // through partial-fraction cancellation (d=8: ~7 digits lost; d=12: ~13;
        // d=10). Each must now be PSD to the float noise floor.
        for (d, s) in [(8usize, 3usize), (10, 4), (12, 5)] {
            let n = 4 * d;
            // The noise convention at a unit spectrum, as in the `d = 16` case
            // above and for the same reason (gam#4057).
            let tol = spectral_noise_tolerance(&Array1::from_elem(n, 1.0));
            let lambda_min_rel = hybrid_constrained_lambda_min(d, s);
            assert!(
                lambda_min_rel >= -tol,
                "d={d}, m=2, s={s} hybrid constrained spectrum not PSD: \
                 λ_min/λ_max = {lambda_min_rel:.6e} (tol = −{tol:.6e}) (gam#1424)"
            );
        }
    }

    #[test]
    fn a_materially_negative_constrained_spectrum_is_refused_as_an_indefinite_penalty_2735() {
        // The incremental κ realizer retreats from `IndefinitePenalty` and aborts the
        // fit on any other basis error, so the variant is the contract this refusal owes.
        let indefinite = Array2::from_diag(&ndarray::arr1(&[1.0, 0.5, -0.25]));
        let refused = duchon_curvature_factor(&indefinite, 3);
        assert!(
            matches!(refused, Err(BasisError::IndefinitePenalty { .. })),
            "a materially-negative mode must be refused as IndefinitePenalty, got {refused:?}"
        );
        // Control: a negative mode inside the noise floor dim·1e-10·λ_max is lifted to the floor.
        let noise = Array2::from_diag(&ndarray::arr1(&[1.0, 0.5, -1e-12]));
        let factor = duchon_curvature_factor(&noise, 3).expect("rounding is not refused");
        let lifted = fast_ata(&factor)[[2, 2]];
        assert!(lifted > 0.0 && lifted < 1e-10, "the mode of rounding became {lifted:e}");
    }

    /// gam#2735: at the stress fixture's order (`d = 6`, `Linear` so `p = 2`,
    /// `s = 2`) the constrained bending penalty stays PSD at long length scales
    /// because the hybrid kernel is formed without its origin constant
    /// `φ(0) = pref · κ^{-2b} · G(0)`, which grows like `ℓ²` and which `Z`
    /// annihilates. On 500 deterministic centres along the fixture's ψ̄ ladder:
    /// 1. `Zᵀ K Z` is PSD to the penalty pipeline's own spectral cutoff at every rung;
    /// 2. `max|K_CC|` stays within `1 + |ψ̄|` of the pure κ → 0 kernel's, because the
    ///    only divergent term left is the `r² ln κ` null-space piece;
    /// 3. restoring the constant (today's representative) moves `Zᵀ K Z` only by
    ///    the roundoff of annihilating it, where today's build is well conditioned;
    /// 4. the restored constant reproduces materially negative modes at the trial.
    #[test]
    fn the_long_length_scale_constrained_penalty_is_psd_without_the_origin_constant_2735() {
        let d = 6;
        let s_order = 2usize;
        let centers = deterministic_centers(d, 500);
        let linear = DuchonNullspaceOrder::Linear;
        let p_order = duchon_p_from_nullspace_order(linear);
        let poly_block = polynomial_block_from_order(centers.view(), linear);
        let z = kernel_constraint_nullspace_from_matrix(poly_block.view())
            .expect("kernel null-space basis must build");
        let column_l1 = (0..z.ncols())
            .map(|col| z.column(col).iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
        let profile = duchon_radial_profile(p_order, s_order, d).expect("profile builds");
        let g0 = profile.origin_value().expect("b > 0 has an origin value");
        let max_abs = |m: &Array2<f64>| m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let project = |m: &Array2<f64>| fast_ab(&fast_atb(&z, m), &z);
        let min_eigenvalue_and_cutoff = |m: &Array2<f64>| {
            let (evals, _) = FaerEigh::eigh(&symmetrize(m), Side::Lower).expect("eigh");
            let min = evals.iter().copied().fold(f64::INFINITY, f64::min);
            (min, spectral_tolerance(&evals))
        };
        let kernel_at = |length_scale: Option<f64>| {
            let kernel =
                DuchonKernel::new(centers.view(), length_scale, s_order as f64, linear, None)
                    .expect("the kernel");
            (kernel.between_centers().expect("its values between the centers"), kernel.chart.scale)
        };
        let (pure_kernel, pure_amp) = kernel_at(None);
        let pure_magnitude = pure_amp * max_abs(&pure_kernel);
        let incumbent_psi_bar = -11.5135_f64;
        let trial_psi_bar = -16.8665_f64;
        let mut restored_at_trial = None;
        for psi_bar in [0.0_f64, -4.0, -8.0, incumbent_psi_bar, -14.19, -15.52825, trial_psi_bar] {
            let length_scale = (-psi_bar).exp();
            let (raw_kernel, amp) = kernel_at(Some(length_scale));
            let kernel = raw_kernel.mapv(|v| v * amp);
            let omega = project(&kernel);
            let (min_ev, cutoff) = min_eigenvalue_and_cutoff(&omega);
            assert!(
                min_ev >= -cutoff,
                "(1) ψ̄={psi_bar}: λ_min(ZᵀKZ) = {min_ev:.3e} is below the cutoff −{cutoff:.3e}"
            );
            let magnitude = max_abs(&kernel);
            // The amplitude is `1/|φ|` at the reference pair, where both kernels are
            // largest. At ψ̄ = 0 this is therefore an equality of two products
            // `φ·(1/φ)`, each within ε of one.
            let rounding = 1.0 + 2.0 * f64::EPSILON;
            assert!(
                magnitude <= (1.0 + psi_bar.abs()) * pure_magnitude * rounding,
                "(2) ψ̄={psi_bar}: max|K_CC| = {magnitude:.3e} exceeds (1 + |ψ̄|) × the pure limit's \
                 {pure_magnitude:.3e}"
            );
            let origin = amp * profile.kappa_scale(1.0 / length_scale) * g0;
            let restored = kernel.mapv(|v| v + origin);
            let restored_omega = project(&restored);
            if psi_bar >= incumbent_psi_bar {
                let gap = max_abs(&(&restored_omega - &omega));
                let annihilation_roundoff =
                    2.0 * z.nrows() as f64 * f64::EPSILON * origin.abs() * column_l1 * column_l1;
                assert!(
                    gap <= annihilation_roundoff,
                    "(3) ψ̄={psi_bar}: restoring φ(0) = {origin:.3e} moves ZᵀKZ by {gap:.3e}, more \
                     than the roundoff of annihilating it ({annihilation_roundoff:.3e})"
                );
            }
            if psi_bar == trial_psi_bar {
                restored_at_trial = Some(restored_omega);
            }
        }
        let restored_omega = restored_at_trial.expect("the ladder ends at the trial");
        let (restored_min, restored_cutoff) = min_eigenvalue_and_cutoff(&restored_omega);
        assert!(
            restored_min < -restored_cutoff,
            "(4) restoring φ(0) at the trial ψ̄ must reproduce the refused spectrum: λ_min = \
             {restored_min:.3e} against the cutoff −{restored_cutoff:.3e}"
        );
    }
}
