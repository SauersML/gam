//! The Gaussian fit whose design reproduces the response exactly. Its criterion
//! has no interior optimum, so it is decided in closed form before any search.

use super::*;
use gam_linalg::matrix::LinearOperator;
use gam_problem::FailureCategory;
use gam_solve::estimate::reml::reml_outer_engine::penalty_matrix_root;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeterministicPenaltyFace {
    /// The exact coefficient lies in this penalty's null space, so unsupported
    /// directions are removed at the infinite-precision face.
    Infinite,
    /// This penalty acts on the exact coefficient and must vanish for the
    /// zero-residual fit to remain attainable.
    Zero,
}

struct ExactGaussianBoundary {
    /// The design the certificate was proved on.
    design: TermCollectionDesign,
    beta: Array1<f64>,
    penalty_faces: Vec<DeterministicPenaltyFace>,
}

/// What the exact Gaussian boundary certificate found.
enum ExactGaussianVerdict {
    /// The request is not a candidate; no design was realized.
    Ineligible,
    /// The realized design does not reproduce the response exactly.
    Interior(TermCollectionDesign),
    /// The resource policy refused the dense certificate on the realized
    /// design, so exactness is not decided.
    Undecided(TermCollectionDesign),
    Boundary(ExactGaussianBoundary),
}

/// Who fits a Gaussian identity standard request.
pub(super) enum GaussianStandardRoute {
    /// The deterministic zero-residual boundary fit.
    Exact(StandardFitResult),
    /// The iterative REML solver, handed the design the boundary check
    /// realized from this request's `spec`, `data` and `resource_policy`, when
    /// it realized one.
    Iterative(Option<TermCollectionDesign>),
}

/// The design every standard fit of `request` realizes, built with the fit's
/// own resource policy so that the REML fit can start from it.
fn realize_standard_design(
    request: &StandardFitRequest<'_>,
) -> Result<TermCollectionDesign, gam_terms::basis::BasisError> {
    gam_terms::smooth::build_term_collection_design_with_policy(
        request.data.view(),
        &request.spec,
        &request.options.resource_policy,
    )
}

/// `Iterative` means the shortcut does not apply and the iterative REML solver
/// owns the fit; it is returned when the exact boundary face's free directions
/// are not identified by the data (see the tangent-precision factorization
/// below). Every `Err` is a malformed request, not a declined shortcut.
fn deterministic_gaussian_standard_fit(
    request: &StandardFitRequest<'_>,
    exact_boundary: Option<ExactGaussianBoundary>,
) -> Result<GaussianStandardRoute, WorkflowError> {
    // A direct library request has not been through the formula's weight checks.
    let weight_sum = request.weights.sum();
    if !(weight_sum.is_finite() && weight_sum > 0.0)
        || request.weights.iter().any(|&weight| weight < 0.0)
        || request.offset.iter().any(|value| !value.is_finite())
    {
        return Err(WorkflowError::InvalidConfig {
            reason: "an exactly reproduced Gaussian fit requires finite offsets and finite \
                     non-negative weights with a positive sum"
                .to_string(),
        });
    }
    let (design, exact_boundary) = match exact_boundary {
        Some(ExactGaussianBoundary {
            design,
            beta,
            penalty_faces,
        }) => (design, Some((beta, penalty_faces))),
        None => (
            realize_standard_design(request).map_err(|err| WorkflowError::InvalidConfig {
                reason: format!(
                    "deterministic Gaussian shortcut could not build its design: {err}"
                ),
            })?,
            None,
        ),
    };
    let p = design.design.ncols();
    let n_penalties = design.penalties.len();
    let (beta, penalty_faces) = match exact_boundary {
        Some(boundary) => boundary,
        None => {
            // Dispatch proved every represented `y - offset` value is
            // identical. Use that exact value instead of recomputing it as a
            // weighted mean: summation round-off could contradict the
            // residual≡0 invariant even though the mathematical mean is
            // unchanged.
            let intercept = request.y[0] - request.offset[0];
            // Dispatch only takes this branch for a spec with a global
            // intercept; the realized design must agree, or the constant
            // would land on no column (or on several) and the fit published
            // as exact would not reproduce `y`.
            if design.intercept_range.len() != 1 || design.intercept_range.end > p {
                return Err(raised_fit_failure(
                    FailureCategory::Invariant,
                    format!(
                        "constant-response Gaussian shortcut needs exactly one intercept \
                         column, got {:?} in a design of width {p}",
                        design.intercept_range,
                    ),
                ));
            }
            let mut beta = Array1::<f64>::zeros(p);
            beta[design.intercept_range.start] = intercept;
            (beta, vec![DeterministicPenaltyFace::Infinite; n_penalties])
        }
    };
    let fitted_eta = design.design.apply(&beta) + &design.affine_offset + request.offset.as_ref();
    let max_abs_eta = fitted_eta
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);

    // The residual is exactly zero, so φ̂ and every coefficient covariance are too.
    // The rest of the inference bundle is assembled at the boundary (#2254).
    let x_dense = design
        .design
        .try_to_dense_arc_with_policy(
            "deterministic Gaussian inference bundle",
            &request.options.resource_policy,
        )
        .map_err(|reason| raised_fit_failure(FailureCategory::Input, reason))?;
    let weights = request.weights.as_ref().clone();
    let xtwx = gam_linalg::faer_ndarray::fast_xt_diag_x(&x_dense, &weights);
    let (infinite_face_penalty, face_weights) =
        joint_infinite_penalty(p, &design.penalties, &penalty_faces);

    // Infinite-face penalties are hard constraints and zero-face ones vanish; the
    // quotient geometry below approximates neither. The saved fit still needs finite
    // smoothing coordinates: the smallest supported log-strength for the lower
    // endpoint, and for the upper one the strength at which the weakest penalized
    // direction dominates the data information by 1/sqrt(ε).
    let has_infinite_face = penalty_faces
        .iter()
        .any(|face| *face == DeterministicPenaltyFace::Infinite);
    let (lambda_infinite, infinite_range_basis, infinite_null_basis, range_eigenvalues) =
        if !has_infinite_face {
            (
                0.0,
                Array2::<f64>::zeros((p, 0)),
                Array2::<f64>::eye(p),
                Vec::new(),
            )
        } else {
            use gam_linalg::faer_ndarray::FaerEigh;
            let symmetric_penalty =
                (&infinite_face_penalty + &infinite_face_penalty.t().to_owned()) * 0.5;
            let (penalty_eigenvalues, penalty_eigenvectors) =
            symmetric_penalty.eigh(faer::Side::Lower).map_err(|error| {
                raised_fit_failure(
                    FailureCategory::Numerical,
                    format!(
                        "deterministic Gaussian shortcut could not resolve the penalty spectrum: {error}"
                    ),
                )
            })?;
            let largest_penalty = penalty_eigenvalues
                .iter()
                .fold(0.0_f64, |largest, &value| largest.max(value.abs()));
            if !(largest_penalty.is_finite() && largest_penalty > 0.0) {
                return Err(raised_fit_failure(
                    FailureCategory::Numerical,
                    "deterministic Gaussian shortcut received penalties with zero numerical rank",
                ));
            }
            let rank_floor = f64::EPSILON * (p.max(1) as f64) * largest_penalty;
            if let Some(&negative) = penalty_eigenvalues
                .iter()
                .filter(|&&value| value < -rank_floor)
                .min_by(|left, right| left.total_cmp(right))
            {
                return Err(raised_fit_failure(
                    FailureCategory::Numerical,
                    format!(
                        "deterministic Gaussian shortcut received a non-PSD penalty \
                     (minimum eigenvalue {negative:.6e}, numerical floor {rank_floor:.6e})"
                    ),
                ));
            }
            let weakest_penalty = penalty_eigenvalues
                .iter()
                .copied()
                .filter(|&value| value > rank_floor)
                .min_by(|left, right| left.total_cmp(right))
                .ok_or_else(|| {
                    raised_fit_failure(
                        FailureCategory::Numerical,
                        "deterministic Gaussian shortcut could not identify a penalized direction",
                    )
                })?;
            // The induced infinity norm bounds the spectral norm of symmetric
            // X'WX. A diagonal-only scale can underestimate a highly correlated
            // design by O(p), leaving some data-informed direction insufficiently
            // constrained at the purported λ→∞ boundary.
            let information_scale = xtwx
                .rows()
                .into_iter()
                .map(|row| row.iter().map(|value| value.abs()).sum::<f64>())
                .fold(0.0_f64, f64::max);
            if !(information_scale.is_finite() && information_scale > 0.0) {
                return Err(raised_fit_failure(
                    FailureCategory::Input,
                    format!(
                        "deterministic Gaussian shortcut: the weighted design carries no information \
                     (‖X'WX‖∞ = {information_scale:e}), so the λ→∞ boundary has no scale"
                    ),
                ));
            }
            let lambda = information_scale / (f64::EPSILON.sqrt() * weakest_penalty);
            if !(lambda.is_finite() && lambda > 0.0) {
                return Err(raised_fit_failure(
                    FailureCategory::Numerical,
                    format!(
                        "deterministic Gaussian shortcut produced invalid boundary precision {lambda}"
                    ),
                ));
            }
            let range_indices: Vec<usize> = penalty_eigenvalues
                .iter()
                .enumerate()
                .filter_map(|(index, &value)| (value > rank_floor).then_some(index))
                .collect();
            let null_indices: Vec<usize> = penalty_eigenvalues
                .iter()
                .enumerate()
                .filter_map(|(index, &value)| (value <= rank_floor).then_some(index))
                .collect();
            let range_basis = penalty_eigenvectors.select(ndarray::Axis(1), &range_indices);
            let null_basis = penalty_eigenvectors.select(ndarray::Axis(1), &null_indices);
            let range_eigenvalues = range_indices
                .iter()
                .map(|&index| penalty_eigenvalues[index])
                .collect();
            (lambda, range_basis, null_basis, range_eigenvalues)
        };
    // `lambda_infinite` belongs to `S_∞`, so penalty `k` has `lambda_infinite · w_k`. A saved λ must
    // equal `checked_exp_log_strength(log λ)` bit for bit, and `exp(ln(x))` is not `x`, so λ is
    // derived from its own logarithm (#2254).
    let log_lambdas: Array1<f64> = penalty_faces
        .iter()
        .zip(&face_weights)
        .map(|(face, weight)| match face {
            DeterministicPenaltyFace::Infinite => lambda_infinite.ln() + weight.ln(),
            DeterministicPenaltyFace::Zero => gam_problem::LOG_STRENGTH_MIN,
        })
        .collect();
    let lambdas = gam_problem::checked_exp_log_strengths(log_lambdas.iter().copied())
        .map(Array1::from_vec)
        .map_err(|error| {
            raised_fit_failure(
                FailureCategory::Numerical,
                format!("deterministic Gaussian shortcut, strengths at the boundary: {error}"),
            )
        })?;

    // Effective degrees of freedom come from the exact constrained influence
    // matrix `F = Z (Z'X'WX Z)⁻¹ Z'X'WX`, whose trace is `dim(Z)`. The joint
    // pseudoinverse of the infinite-face penalty allocates its removed rank
    // across overlapping penalty blocks: `tr_k = tr(S_∞⁺ w_k S_k)`. Producing
    // the WHOLE bundle here — not just the scalar total — keeps `edf_by_block`,
    // `penalty_block_trace`, and `coefficient_influence` descriptions of the same
    // mathematical boundary.
    let (
        penalized_hessian,
        coefficient_gauge,
        edf_total,
        edf_by_block,
        penalty_block_trace,
        edf_rank_bound,
        coefficient_influence,
    ) = {
        use gam_linalg::faer_ndarray::FaerCholesky;
        // A mixed zero/infinite face has no finite ambient Hessian: representing
        // both endpoints at once creates an impossible condition number. Work
        // on its exact tangent space Z = null(S_infinite) instead. Data identify
        // A = Z' X'WX Z there; the orthogonal normal space is a hard constraint.
        let z = &infinite_null_basis;
        let u = &infinite_range_basis;
        let free_dim = z.ncols();
        // A zero face is a REML optimum only because the criterion is
        // unbounded there: the response lies exactly in a column space of
        // dimension `free_dim` that the data could have missed. That needs more
        // supported rows than free directions. With `free_dim >= n+` the free
        // columns span every supported response, so the exact fit is automatic
        // interpolation, the profiled criterion stays bounded, and certifying
        // phi = 0 with zero covariance would be wrong. The square case
        // `free_dim == n+` has a nonsingular `A` and would pass the
        // factorization below, so it is declined here.
        let supported_rows =
            gam_solve::model_types::weighted_row_count(request.weights.view());
        if free_dim >= supported_rows {
            return Ok(GaussianStandardRoute::Iterative(Some(design)));
        }
        let raw_free_information = z.t().dot(&xtwx.dot(z));
        let free_information = (&raw_free_information + &raw_free_information.t().to_owned()) * 0.5;
        let influence = if free_dim == 0 {
            Array2::<f64>::zeros((p, p))
        } else {
            let (equilibrated, scale) = gam_linalg::decision::equilibrate_gram(&free_information);
            // `Z'X'WX Z` is positive definite only when the data identify every free
            // direction. Where they do not, as in a double-penalized smooth with
            // `p > n`, the shrinkage penalty sets the effective rank and the exact face
            // is not the REML optimum, so the iterative solver takes the fit (#1089).
            let Ok(chol) = equilibrated.cholesky(faer::Side::Lower) else {
                return Ok(GaussianStandardRoute::Iterative(Some(design)));
            };
            let solve_free = |rhs: &Array2<f64>| {
                let mut scaled_rhs = rhs.clone();
                for row in 0..scaled_rhs.nrows() {
                    scaled_rhs
                        .row_mut(row)
                        .mapv_inplace(|value| value / scale[row]);
                }
                let mut solution = chol.solve_mat(&scaled_rhs);
                for row in 0..solution.nrows() {
                    solution
                        .row_mut(row)
                        .mapv_inplace(|value| value / scale[row]);
                }
                solution
            };
            let tangent_score = z.t().dot(&xtwx);
            z.dot(&solve_free(&tangent_score))
        };
        let boundary_gauge = gam_problem::gauge::Gauge::from_block_transforms(&[z.clone()]);

        {
            let mut raw_traces = vec![0.0_f64; n_penalties];
            let mut trace_bands = vec![0.0_f64; n_penalties];
            let mut block_ranks = vec![0_usize; n_penalties];
            let mut scaled_range = u.clone();
            for (column, &eigenvalue) in range_eigenvalues.iter().enumerate() {
                scaled_range
                    .column_mut(column)
                    .mapv_inplace(|value| value / eigenvalue);
            }
            let joint_penalty_pseudoinverse = scaled_range.dot(&u.t());
            let apply_pseudoinverse = |values: &mut [f64]| -> Result<(), WorkflowError> {
                let applied = joint_penalty_pseudoinverse.dot(&ndarray::ArrayView1::from(&*values));
                for (slot, value) in values.iter_mut().zip(applied.iter()) {
                    *slot = *value;
                }
                Ok(())
            };
            let inverse_one_norm = gam_linalg::condition::estimate_inverse_one_norm(
                p,
                apply_pseudoinverse,
                apply_pseudoinverse,
            )?;
            for (kk, block) in design.penalties.iter().enumerate() {
                let r = block.col_range.clone();
                // A block's degrees of freedom are capped by `rank(S_k)`, not by its
                // column count, which includes the penalty's null space (#2470).
                let root = penalty_matrix_root(&block.local).map_err(|reason| {
                    raised_fit_failure(
                        FailureCategory::Numerical,
                        format!(
                            "deterministic Gaussian shortcut penalty {kk} rank factorization \
                             failed: {reason}"
                        ),
                    )
                })?;
                block_ranks[kk] = root.nrows();
                if penalty_faces[kk] == DeterministicPenaltyFace::Infinite {
                    // tr(S_∞⁺w_kS_k) = w_k Σ_c r_cᵀ S_∞⁺ r_c over the root's modes. The
                    // pseudoinverse reproduces the root's projection onto the
                    // joint range, so that projection is the right-hand side its
                    // residual is priced against.
                    let mut root_columns = Array2::<f64>::zeros((p, root.nrows()));
                    root_columns.slice_mut(ndarray::s![r, ..]).assign(&root.t());
                    let projected = u.dot(&u.t().dot(&root_columns));
                    let solution = joint_penalty_pseudoinverse.dot(&root_columns);
                    let (trace, band) = gam_linalg::roundoff::solved_penalty_trace(
                        face_weights[kk],
                        projected.view(),
                        solution.view(),
                        infinite_face_penalty.view(),
                        inverse_one_norm,
                    )
                    .map_err(|reason| {
                        raised_fit_failure(
                            FailureCategory::Numerical,
                            format!(
                                "deterministic Gaussian shortcut penalty {kk} trace band failed: \
                                 {reason}"
                            ),
                        )
                    })?;
                    raw_traces[kk] = trace;
                    trace_bands[kk] = band;
                }
            }
            // At the mixed boundary, only infinite-face penalties constrain a
            // coefficient direction. Zero-face blocks contribute no limiting
            // rank, even though their finite representation is the smallest
            // positive strength admitted by the solver's log domain, and they
            // publish a zero trace.
            //
            // The infinite-face traces add to the joint boundary rank exactly,
            // `Σ_k tr(S_∞⁺w_kS_k) = tr(S_∞⁺S_∞) = rank(S_∞)`. A computed sum away from
            // that rank by more than the traces' bands means the pseudoinverse and
            // the penalties are not one operator. Normalizing the shares to the
            // rank used to hide that, so it refuses instead (#2901).
            let joint_penalty_rank = u.ncols();
            let mut measured_infinite_trace = gam_math::sparse_grid::CompensatedSum::default();
            let mut infinite_trace_band = gam_math::sparse_grid::CompensatedSum::default();
            for ((&trace, &band), face) in raw_traces
                .iter()
                .zip(trace_bands.iter())
                .zip(penalty_faces.iter())
            {
                if *face == DeterministicPenaltyFace::Infinite {
                    measured_infinite_trace.add(trace);
                    infinite_trace_band.add(band);
                }
            }
            let measured_infinite_trace = measured_infinite_trace.value();
            let infinite_trace_band = infinite_trace_band.value();
            if !((measured_infinite_trace - joint_penalty_rank as f64).abs() <= infinite_trace_band)
            {
                return Err(raised_fit_failure(
                    FailureCategory::Numerical,
                    format!(
                        "deterministic Gaussian shortcut: the infinite-face traces sum to \
                         {measured_infinite_trace:.6e}, away from the joint boundary rank \
                         {joint_penalty_rank} by more than their band {infinite_trace_band:.4e}"
                    ),
                ));
            }
            // #2901: `tr(S_∞⁺w_kS_k) ≤ rank_k` holds because `w_kS_k ⪯ S_∞`, whatever the
            // data, so every block is certified structurally.
            let rank_bounds = vec![
                gam_solve::estimate::EdfRankBound::Certified(
                    gam_solve::estimate::EdfRankCertificate::Structural
                );
                n_penalties
            ];
            let bundle = gam_solve::estimate::penalized_edf_bundle_within_bands(
                &raw_traces,
                &trace_bands,
                &rank_bounds,
                &block_ranks,
                p,
                free_dim as f64,
            )
            .map_err(|error| WorkflowError::Fit(FitFailure::from(error)))?;
            (
                free_information,
                boundary_gauge,
                bundle.edf_total,
                bundle.edf_by_block,
                bundle.penalty_block_trace,
                bundle.rank_bound,
                Some(influence),
            )
        }
    };
    // IRLS working response for the identity link is the raw response y (η
    // absorbs the offset); the working weights are the prior weights.
    let working_response = request.y.as_ref().clone();
    let penalized_hessian_precision =
        gam_problem::dispersion_cov::UnscaledPrecision::wrap(penalized_hessian.clone());
    let inference = gam_solve::estimate::FitInference {
        edf_by_block,
        penalty_block_trace,
        edf_rank_bound,
        edf_total,
        smoothing_correction: None,
        smoothing_correction_method: None,
        smoothing_correction_first_order: None,
        smoothing_correction_absence: None,
        penalized_hessian: penalized_hessian_precision.clone(),
        // Exact fit ⇒ residual variance is exactly zero.
        dispersion: gam_solve::estimate::Dispersion::ZERO_ESTIMATE,
        factorized_standard_errors: None,
        smoothing_correction_factorized: None,
        beta_covariance_frequentist: None,
        coefficient_influence,
        // `X'WX` is stored beside `H` in the gauge's active frame (gam#3346).
        // Every penalty vanishes on the tangent face, so there the Gram
        // `Z'X'WX Z` is the penalized Hessian itself.
        weighted_gram: Some(penalized_hessian.clone()),
        identified_subspace: None,
    };
    let geometry = Some(gam_solve::estimate::FitGeometry {
        coefficient_gauge,
        penalized_hessian: penalized_hessian_precision,
        constrained_posterior: None,
        working: Some(gam_solve::estimate::WorkingGeometry {
            weights,
            response: working_response,
        }),
    });
    let fit = gam_solve::estimate::UnifiedFitResult::try_from_parts(
        gam_solve::estimate::UnifiedFitResultParts {
            blocks: vec![gam_solve::estimate::FittedBlock {
                beta: beta.clone(),
                role: gam_problem::BlockRole::Mean,
                edf: edf_total,
                lambdas: lambdas.clone(),
            }],
            training_sample_size: gam_solve::model_types::weighted_row_count(
                request.weights.view(),
            ),
            training_response_fingerprint: Some(
                gam_solve::model_types::training_response_fingerprint(&[
                    request.y.view(),
                    request.weights.view(),
                ]),
            ),
            log_lambdas,
            lambdas,
            likelihood_family: Some(request.family.clone()),
            likelihood_scale: gam_problem::LikelihoodScaleMetadata::ProfiledGaussian,
            // With `φ̂ = 0` the profiled likelihood is unbounded, so the fit has
            // neither a normalized log-density nor a criterion to report (#2595).
            log_likelihood_normalization: gam_problem::LogLikelihoodNormalization::UserProvided,
            log_likelihood: 0.0,
            deviance: 0.0,
            reml_score: None,
            stable_penalty_term: 0.0,
            penalized_objective: None,
            outer_iterations: 0,
            outer_converged: true,
            outer_gradient_norm: Some(0.0),
            standard_deviation: 0.0,
            covariance_conditional: Some(ndarray::Array2::<f64>::zeros((p, p))),
            covariance_corrected: None,
            inference: Some(inference),
            fitted_link: gam_solve::estimate::FittedLinkState::Standard(None),
            geometry,
            block_states: Vec::new(),
            pirls_status: gam_solve::pirls::PirlsStatus::Converged,
            max_abs_eta,
            constraint_kkt: None,
            artifacts: Default::default(),
            inner_cycles: 0,
        },
    )
    .map_err(|err| {
        WorkflowError::Fit(
            FitFailure::from(err).context("deterministic Gaussian shortcut produced invalid fit"),
        )
    })?;
    let resolvedspec =
        freeze_term_collection_from_design(&request.spec, &design).map_err(|err| {
            WorkflowError::InvalidConfig {
                reason: format!("deterministic Gaussian shortcut could not freeze design: {err}"),
            }
        })?;
    Ok(GaussianStandardRoute::Exact(StandardFitResult {
        fit,
        design,
        resolvedspec,
        basis_adequacy: Vec::new(),
        adaptive_bases: adaptive_bases(&request.spec),
        evidence_only: false,
        kappa_timing: None,
        saved_link_state: gam_solve::estimate::FittedLinkState::Standard(None),
        wiggle_knots: None,
        wiggle_degree: None,
        wiggle_penalty_metadata: None,
        working_rows: None,
        row_scale: gam_terms::smooth::Scale::PROFILED,
        row_copies: None,
    }))
}

pub(super) fn gaussian_response_is_constant(request: &StandardFitRequest<'_>) -> bool {
    if !request.family.is_gaussian_identity() || request.y.is_empty() {
        return false;
    }
    // An anchor adds an offset that only the realized design knows, and this check
    // does not build one.
    if gam_terms::smooth::term_collection_has_nonzero_anchor(&request.spec) {
        return false;
    }
    // The constant goes on the global intercept. A design without one (`0 + x`,
    // `0 + factor`) goes to the certificate on its realized design instead.
    if !gam_terms::smooth::term_collection_has_global_intercept(&request.spec) {
        return false;
    }
    // Every other coefficient is zero on this route, which a bound can exclude.
    let admits_zero = |term: &gam_terms::smooth::LinearTermSpec| {
        term.coefficient_min.is_none_or(|min| min <= 0.0)
            && term.coefficient_max.is_none_or(|max| max >= 0.0)
            && match term.coefficient_geometry {
                gam_terms::smooth::LinearCoefficientGeometry::Unconstrained => true,
                gam_terms::smooth::LinearCoefficientGeometry::Bounded { min, max, .. } => {
                    min < 0.0 && max > 0.0
                }
            }
    };
    if !request.spec.linear_terms.iter().all(admits_zero) {
        return false;
    }
    // The fit is exact when `y − offset` is constant, whatever `y` itself does.
    if request.y.len() != request.offset.len() {
        return false;
    }
    let mut adjusted = request.y.iter().zip(request.offset.iter());
    let Some((&first_y, &first_offset)) = adjusted.next() else {
        return false;
    };
    let first = first_y - first_offset;
    if !first.is_finite() {
        return false;
    }
    for (&yi, &oi) in adjusted {
        let value = yi - oi;
        if !value.is_finite() || value != first {
            return false;
        }
    }
    true
}

fn exact_gaussian_coefficients(
    x: &Array2<f64>,
    adjusted_response: &Array1<f64>,
    weights: &Array1<f64>,
    subspace: Option<(&Array2<f64>, f64)>,
) -> Option<Array1<f64>> {
    let p = x.ncols();
    let (reduced_x_storage, basis, rotation_radius) = match subspace {
        Some((z, radius)) => (
            std::borrow::Cow::Owned(gam_linalg::faer_ndarray::fast_ab(x, z)),
            Some(z),
            radius,
        ),
        None => (std::borrow::Cow::Borrowed(x), None, 0.0),
    };
    let reduced_x: &Array2<f64> = &reduced_x_storage;
    if !rotation_radius.is_finite() {
        return None;
    }
    if adjusted_response.len() != reduced_x.nrows() || weights.len() != reduced_x.nrows() {
        return None;
    }
    let reduced_p = reduced_x.ncols();
    let beta = if reduced_p == 0 {
        Array1::<f64>::zeros(p)
    } else {
        let gram = gam_linalg::faer_ndarray::fast_xt_diag_x(reduced_x, weights);
        let rhs_matrix = gam_linalg::faer_ndarray::fast_xt_diag_y(
            reduced_x,
            weights,
            &adjusted_response.view().insert_axis(ndarray::Axis(1)),
        );
        let rhs = rhs_matrix.column(0).to_owned();
        // `fast_xt_diag_x` mirrors on every backend.
        let reduced_beta = gam_linalg::utils::certified_symmetric_solve(
            &gram,
            gam_linalg::roundoff::SymmetricAssembly::Mirrored,
            &rhs,
            "deterministic Gaussian normal equations",
        )
        .ok()?
        .into_solution();
        match basis {
            Some(z) => z.dot(&reduced_beta),
            None => reduced_beta,
        }
    };
    let fitted = x.dot(&beta);
    let operations = (p + 1) as f64;
    let roundoff = operations * f64::EPSILON;
    if !(roundoff < 1.0) {
        return None;
    }
    let gamma = roundoff / (1.0 - roundoff);
    // A computed subspace is rotated away from the exact one by at most
    // `rotation_radius` (see `embedded_penalty_null_basis`). An exact coefficient
    // β* in the exact subspace therefore lies within `rotation_radius·‖β*‖₂` of the
    // computed span, and the weighted least-squares residual on that span is no
    // larger than the residual at that nearest point:
    //   ‖W^{1/2} r‖₂ ≤ ‖W^{1/2} X‖_F · rotation_radius · ‖β*‖₂,
    // evaluated at the computed coefficient. A row of positive weight w carries at
    // most that norm over √w, on top of the rounding of its own dot product.
    let rotation_residual = if rotation_radius > 0.0 {
        let weighted_frobenius = x
            .rows()
            .into_iter()
            .zip(weights.iter())
            .map(|(row, &weight)| weight * row.iter().map(|value| value * value).sum::<f64>())
            .sum::<f64>()
            .sqrt();
        let beta_norm = beta.iter().map(|value| value * value).sum::<f64>().sqrt();
        weighted_frobenius * rotation_radius * beta_norm
    } else {
        0.0
    };
    for row in 0..x.nrows() {
        if weights[row] == 0.0 {
            continue;
        }
        let operand_scale = adjusted_response[row].abs()
            + x.row(row)
                .iter()
                .zip(beta.iter())
                .map(|(&value, &coefficient)| (value * coefficient).abs())
                .sum::<f64>();
        let residual = (adjusted_response[row] - fitted[row]).abs();
        let allowed = gamma * operand_scale + rotation_residual / weights[row].sqrt();
        if !(residual.is_finite() && residual <= allowed) {
            return None;
        }
    }
    // A zero-residual coefficient defines a deterministic Gaussian law only
    // when it is unique on the positive-weight support. A certified solve
    // residual alone cannot establish that: when n < p an underdetermined
    // design can interpolate arbitrary responses while still admitting
    // infinitely many coefficient vectors. Certify the injectivity promised by
    // `exact_gaussian_boundary` directly on the reduced design's positive-weight
    // support. Positive row scaling cannot change exact rank, so omitting it
    // here also makes the structural certificate invariant to a uniform
    // rescaling of all positive likelihood weights. Every certificate here is
    // a conjunct, so the rank-revealing QR runs last: a noisy response is
    // refused by the residual bound above without paying for it.
    if reduced_p > 0 {
        let positive_rows: Vec<usize> = weights
            .iter()
            .enumerate()
            .filter_map(|(row, &weight)| (weight > 0.0).then_some(row))
            .collect();
        if positive_rows.len() < reduced_p {
            return None;
        }
        // Every row already on the support needs no copy of the design.
        let positive_weight_reduced_x = if positive_rows.len() == reduced_x.nrows() {
            std::borrow::Cow::Borrowed(reduced_x)
        } else {
            std::borrow::Cow::Owned(Array2::from_shape_fn(
                (positive_rows.len(), reduced_p),
                |(weighted_row, column)| {
                    let row = positive_rows[weighted_row];
                    reduced_x[[row, column]]
                },
            ))
        };
        let rank = gam_linalg::faer_ndarray::rrqr_with_permutation(&*positive_weight_reduced_x)
            .ok()?
            .rank;
        if rank != reduced_p {
            return None;
        }
    }
    Some(beta)
}

/// Whether some row lies so far from the least-squares fit that no exact fit
/// exists. It reads the design in chunks of rows, and noise shows in the first.
///
/// `false` decides nothing: [`exact_gaussian_coefficients`] does. So a row counts
/// only when the rounding of the solve cannot explain it. The certified solve
/// needs `κ(X)² ≲ 1/ε`, and the error it leaves in a fitted value is at most about
/// `ε·κ(X)·‖W^{1/2}X‖·‖β‖/√w ≤ √ε·‖W^{1/2}X‖·‖β‖/√w`.
fn a_row_refutes_an_exact_fit(
    design: &gam_linalg::matrix::DesignMatrix,
    adjusted_response: &Array1<f64>,
    weights: &Array1<f64>,
) -> bool {
    let Ok(gram) = design.diag_xtw_x(weights) else {
        return false;
    };
    let Ok(rhs) = design.compute_xtwy(weights, adjusted_response) else {
        return false;
    };
    let Ok(solution) = gam_linalg::utils::certified_symmetric_solve(
        &gram,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        &rhs,
        "Gaussian normal equations before the exact-fit test",
    ) else {
        return false;
    };
    let beta = solution.into_solution();
    let (n, p) = (design.nrows(), design.ncols());
    let gamma = gam_linalg::roundoff::accumulation_growth(p + 1);
    let solve_error = (f64::EPSILON * gram.diag().sum() * beta.dot(&beta)).sqrt();
    let chunk = gam_linalg::utils::row_chunk_for_byte_budget(n, p);
    for start in (0..n).step_by(chunk) {
        let Ok(rows) = design.try_row_chunk(start..(start + chunk).min(n)) else {
            return false;
        };
        for (row, x) in (start..).zip(rows.rows()) {
            let (y, weight) = (adjusted_response[row], weights[row]);
            if weight == 0.0 {
                continue;
            }
            let (mut fitted, mut operands) = (0.0, y.abs());
            for (&value, &coefficient) in x.iter().zip(&beta) {
                fitted += value * coefficient;
                operands += (value * coefficient).abs();
            }
            if (y - fitted).abs() > gamma * operands + solve_error / weight.sqrt() {
                return true;
            }
        }
    }
    false
}

/// [`a_row_refutes_an_exact_fit`] for a few rows per column, spread over the data, at a cost that
/// does not grow with the rows. An exact fit of all rows is one of any of them, so what refutes it
/// here refutes it for all.
fn a_few_rows_refute_an_exact_fit(
    design: &gam_linalg::matrix::DesignMatrix,
    adjusted_response: &Array1<f64>,
    weights: &Array1<f64>,
) -> bool {
    let (n, few) = (design.nrows(), 4 * design.ncols());
    if n <= few {
        return false;
    }
    let picked: Vec<usize> = (0..few).map(|k| k * n / few).collect();
    let Ok(rows) = design.try_row_gather(&picked) else {
        return false;
    };
    let of_them = |values: &Array1<f64>| Array1::from_iter(picked.iter().map(|&row| values[row]));
    a_row_refutes_an_exact_fit(&rows.into(), &of_them(adjusted_response), &of_them(weights))
}

#[cfg(test)]
mod exact_gaussian_boundary_tests {
    use super::{a_few_rows_refute_an_exact_fit, exact_gaussian_coefficients};
    use ndarray::{Array1, Array2, array};

    /// Noise far below the response shows in a few of the rows, and an exact response is never
    /// refuted by them. With no more rows than that, they decide nothing.
    #[test]
    fn a_few_rows_refute_noise_and_no_exact_response() {
        let n = 400;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| (i as f64 / n as f64).powi(j as i32));
        let exact = x.dot(&array![1.5, -2.0, 0.25]);
        let noisy = &exact + &Array1::from_shape_fn(n, |i| 1e-3 * (12.9898 * i as f64).sin());
        let weights = Array1::ones(n);
        let refuted = |rows: usize, response: &Array1<f64>| {
            a_few_rows_refute_an_exact_fit(
                &x.slice(ndarray::s![..rows, ..]).to_owned().into(),
                &response.slice(ndarray::s![..rows]).to_owned(),
                &weights.slice(ndarray::s![..rows]).to_owned(),
            )
        };
        assert!(refuted(n, &noisy));
        assert!(!refuted(n, &exact));
        assert!(!refuted(12, &noisy));
    }

    #[test]
    fn underdetermined_exact_interpolator_is_not_a_deterministic_boundary() {
        let x = array![[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]];
        let response = array![1.0, 2.0];
        let weights = array![1.0, 1.0];

        assert!(
            exact_gaussian_coefficients(&x, &response, &weights, None).is_none(),
            "an n < p interpolator does not identify a unique deterministic Gaussian law"
        );
    }

    #[test]
    fn full_rank_exact_interpolator_remains_a_deterministic_boundary() {
        let x = array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let response = array![1.25, -0.75, 0.5];
        let weights = array![1.0, 2.0, 0.5];

        let beta = exact_gaussian_coefficients(&x, &response, &weights, None)
            .expect("a full-rank exact design has a unique deterministic coefficient");
        assert_eq!(beta.len(), 2);
        assert!((beta[0] - 1.25).abs() <= 16.0 * f64::EPSILON);
        assert!((beta[1] + 0.75).abs() <= 16.0 * f64::EPSILON);
    }
}

#[cfg(test)]
mod exact_gaussian_boundary_design_reuse_tests {
    use super::*;
    use csv::StringRecord;
    use gam_data::encode_recordswith_inferred_schema;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    fn noisy_surface() -> Dataset {
        let mut rng = StdRng::seed_from_u64(3261);
        let headers: Vec<String> = ["x0", "x1", "y"].iter().map(|h| h.to_string()).collect();
        let rows = (0..240)
            .map(|_| {
                let x0: f64 = rng.random();
                let x1: f64 = rng.random();
                let noise: f64 = rng.random::<f64>() - 0.5;
                let y = (3.0 * x0).sin() * (2.0 * x1).cos() + 0.2 * noise;
                StringRecord::from(vec![x0.to_string(), x1.to_string(), y.to_string()])
            })
            .collect();
        encode_recordswith_inferred_schema(headers, rows).expect("encode")
    }

    fn standard_request<'a>(data: &'a Dataset) -> StandardFitRequest<'a> {
        request_for("y ~ te(x0, x1)", data)
    }

    fn request_for<'a>(formula: &str, data: &'a Dataset) -> StandardFitRequest<'a> {
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            ..FitConfig::default()
        };
        match materialize(formula, data, &config)
            .expect("materialize")
            .request
        {
            FitRequest::Standard(request) => request,
            _ => panic!("a Gaussian formula materializes a standard request"),
        }
    }

    /// Noise is seen in the rows, so the design of two smooths stays in blocks. A
    /// line in the same covariates passes the row test and still reaches the
    /// boundary.
    #[test]
    fn only_an_exact_response_makes_a_dense_copy_of_the_design() {
        let mut data = noisy_surface();
        let formula = "y ~ s(x0) + s(x1)";
        match exact_gaussian_boundary(&request_for(formula, &data)).expect("boundary check") {
            ExactGaussianVerdict::Interior(design) => assert!(design.design.as_dense().is_none()),
            _ => panic!("a noisy response has no exact fit"),
        }
        for mut row in data.values.rows_mut() {
            row[2] = 1.5 - 2.0 * row[0] + 0.25 * row[1];
        }
        match exact_gaussian_boundary(&request_for(formula, &data)).expect("boundary check") {
            ExactGaussianVerdict::Boundary(boundary) => {
                assert!(boundary.design.design.as_dense().is_some());
            }
            _ => panic!("a line is an exact fit of two smooths"),
        }
    }

    /// The boundary certificate refuses a noisy response after realizing the
    /// full design; the REML fit must start from that design, and doing so
    /// must be the same fit as realizing it again.
    #[test]
    fn refused_boundary_hands_the_fit_its_realized_design() {
        let data = noisy_surface();
        let request = standard_request(&data);
        let GaussianStandardRoute::Iterative(Some(design)) =
            try_deterministic_gaussian_standard_fit(&request).expect("boundary check")
        else {
            panic!("a noisy te() response is refused with its realized design");
        };
        let rebuilt = realize_standard_design(&request).expect("rebuild");
        assert_eq!(design.design.to_dense(), rebuilt.design.to_dense());
        assert_eq!(design.affine_offset, rebuilt.affine_offset);
        assert_eq!(design.penalties.len(), rebuilt.penalties.len());
        for (handed, fresh) in design.penalties.iter().zip(&rebuilt.penalties) {
            assert_eq!(handed.col_range, fresh.col_range);
            assert_eq!(handed.local, fresh.local);
        }

        let on_design = fit_standard_model(request, Some(design)).expect("reused fit");
        let fresh = fit_standard_model(standard_request(&data), None).expect("fresh fit");
        assert_eq!(on_design.fit.log_lambdas, fresh.fit.log_lambdas);
        assert_eq!(on_design.fit.beta, fresh.fit.beta);
        assert_eq!(
            on_design.design.design.to_dense(),
            fresh.design.design.to_dense()
        );
    }
}

#[cfg(test)]
mod square_exact_gaussian_design_tests {
    use super::*;
    use csv::StringRecord;
    use gam_data::encode_recordswith_inferred_schema;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    const N: usize = 8;

    fn noisy_curve() -> Dataset {
        let mut rng = StdRng::seed_from_u64(4127);
        let headers: Vec<String> = ["x", "y"].iter().map(|h| h.to_string()).collect();
        let rows = (0..N)
            .map(|i| {
                let x = i as f64 / (N - 1) as f64;
                let noise: f64 = rng.random::<f64>() - 0.5;
                let y = (2.0 * std::f64::consts::PI * x).sin() + 0.6 * noise;
                StringRecord::from(vec![x.to_string(), y.to_string()])
            })
            .collect();
        encode_recordswith_inferred_schema(headers, rows).expect("encode")
    }

    fn standard_request<'a>(data: &'a Dataset) -> StandardFitRequest<'a> {
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            ..FitConfig::default()
        };
        match materialize("y ~ s(x, bs='cr', k=8)", data, &config)
            .expect("materialize")
            .request
        {
            FitRequest::Standard(request) => request,
            _ => panic!("a Gaussian s() formula materializes a standard request"),
        }
    }

    /// With as many coefficients as rows, the design interpolates any
    /// response, so the exact fit carries no evidence of a zero residual
    /// variance. The shortcut must decline it instead of reporting phi = 0.
    #[test]
    fn square_design_interpolation_is_not_a_deterministic_fit() {
        let data = noisy_curve();
        let request = standard_request(&data);
        assert!(
            matches!(
                exact_gaussian_boundary(&request).expect("boundary check"),
                ExactGaussianVerdict::Boundary(_)
            ),
            "precondition: a square full-rank design certifies an exact boundary"
        );
        match try_deterministic_gaussian_standard_fit(&request).expect("route") {
            GaussianStandardRoute::Iterative(Some(design)) => {
                assert_eq!(design.design.ncols(), N, "the design is square");
            }
            GaussianStandardRoute::Iterative(None) => {
                panic!("the declined route must hand over its realized design")
            }
            GaussianStandardRoute::Exact(_) => {
                panic!("square-design interpolation was certified as an exact fit")
            }
        }
    }
}

#[cfg(test)]
mod constant_response_intercept_tests {
    use super::*;
    use csv::StringRecord;
    use gam_data::encode_recordswith_inferred_schema;

    fn constant_response() -> Dataset {
        let headers: Vec<String> = ["x", "y"].iter().map(|h| h.to_string()).collect();
        let rows = (0..40)
            .map(|i| {
                let x = 0.1 + 0.05 * i as f64;
                StringRecord::from(vec![x.to_string(), "5".to_string()])
            })
            .collect();
        encode_recordswith_inferred_schema(headers, rows).expect("encode")
    }

    fn standard_request<'a>(formula: &str, data: &'a Dataset) -> StandardFitRequest<'a> {
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            ..FitConfig::default()
        };
        match materialize(formula, data, &config)
            .expect("materialize")
            .request
        {
            FitRequest::Standard(request) => request,
            _ => panic!("a Gaussian linear formula materializes a standard request"),
        }
    }

    /// The constant-response shortcut places `y - offset` on the global
    /// intercept column. With the intercept removed (`0 + x`) there is no
    /// such column, so the shortcut would publish β = 0 — fitted η = 0 while
    /// y = 5 — as an exact fit with φ̂ = 0 and zero covariance. The shortcut
    /// must decline, and the exact-boundary certificate must refuse a design
    /// that cannot reproduce the response.
    #[test]
    fn no_intercept_constant_response_is_not_an_exact_fit() {
        let data = constant_response();
        let with_intercept = standard_request("y ~ x", &data);
        assert!(
            gaussian_response_is_constant(&with_intercept),
            "a constant response under an intercept is the exact intercept-only fit"
        );

        let request = standard_request("y ~ 0 + x", &data);
        assert!(
            !gaussian_response_is_constant(&request),
            "no intercept column can carry the constant"
        );
        let route = try_deterministic_gaussian_standard_fit(&request).expect("route");
        assert!(
            matches!(route, GaussianStandardRoute::Iterative(_)),
            "y = 5 is not in the span of 0 + x, so the fit is not exact"
        );
    }

    /// The shortcut sets every slope to zero, which these bounds exclude.
    #[test]
    fn a_slope_bounded_away_from_zero_is_not_the_intercept_only_fit() {
        let data = constant_response();
        for term in ["linear(x, min=1, max=2)", "bounded(x, min=1, max=2)"] {
            let request = standard_request(&format!("y ~ {term}"), &data);
            assert!(!gaussian_response_is_constant(&request), "{term}");
        }
        assert!(gaussian_response_is_constant(&standard_request("y ~ nonnegative(x)", &data)));
    }
}

/// Certify that a Gaussian design represents its adjusted response exactly and
/// identify the asymptotic face of every smoothing precision.
///
/// A profiled Gaussian likelihood has no finite-density interior optimum when
/// `y - offset = X beta` exactly: its residual variance is zero and the correct
/// fitted law is the same deterministic boundary used by the constant-response
/// route. For a penalized design the boundary can be mixed: a penalty whose
/// null space still represents the response goes to infinite precision, while
/// a penalty acting on the unique exact coefficient goes to zero. A default
/// double-penalty `s(x)` on an exact line is the canonical case: roughness goes
/// to infinity and null-space shrinkage goes to zero.
///
/// The full and every restricted normal equation must have a unique certified
/// solution, and each final row must pass the `gamma_(p+1)` dot-product bound.
/// Thus a merely small residual cannot enter this route.
fn exact_gaussian_boundary(
    request: &StandardFitRequest<'_>,
) -> Result<ExactGaussianVerdict, WorkflowError> {
    if !request.family.is_gaussian_identity()
        || request.y.is_empty()
        || !request.spec.random_effect_terms.is_empty()
        || request.options.linear_constraints.is_some()
        || request.wiggle.is_some()
        || !request.penalty_block_gamma_priors.is_empty()
        || request.spec.linear_terms.iter().any(|term| {
            !matches!(
                &term.coefficient_geometry,
                gam_terms::smooth::LinearCoefficientGeometry::Unconstrained
            ) || term.coefficient_min.is_some()
                || term.coefficient_max.is_some()
        })
        || request.y.len() != request.offset.len()
        || request.y.len() != request.weights.len()
    {
        return Ok(ExactGaussianVerdict::Ineligible);
    }
    let design = realize_standard_design(request).map_err(|err| WorkflowError::InvalidConfig {
        reason: format!("deterministic Gaussian candidate could not build its design: {err}"),
    })?;
    if design.design.ncols() == 0 || design.linear_constraints.is_some() {
        return Ok(ExactGaussianVerdict::Interior(design));
    }
    let adjusted_response = request.y.as_ref() - request.offset.as_ref() - &design.affine_offset;
    if adjusted_response.iter().any(|value| !value.is_finite())
        || request
            .weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
    {
        return Ok(ExactGaussianVerdict::Interior(design));
    }
    // Noise shows in a few rows, and most responses are noisy. The design keeps a dense copy once
    // it has one, as long as the fit itself.
    if a_few_rows_refute_an_exact_fit(&design.design, &adjusted_response, request.weights.as_ref())
        || (design.design.as_dense().is_none()
            && a_row_refutes_an_exact_fit(
                &design.design,
                &adjusted_response,
                request.weights.as_ref(),
            ))
    {
        return Ok(ExactGaussianVerdict::Interior(design));
    }
    // The certificate factors the dense design, so it is admitted through the
    // fit's own resource policy. A refusal leaves the question undecided; it
    // is not evidence either way, and the iterative solver owns the fit.
    let x = match design.design.try_to_dense_arc_with_policy(
        "deterministic Gaussian boundary",
        &request.options.resource_policy,
    ) {
        Ok(x) => x,
        Err(_) => return Ok(ExactGaussianVerdict::Undecided(design)),
    };
    let x: &Array2<f64> = &x;
    let Some(beta) =
        exact_gaussian_coefficients(x, &adjusted_response, request.weights.as_ref(), None)
    else {
        return Ok(ExactGaussianVerdict::Interior(design));
    };

    let p = x.ncols();
    let mut penalty_faces = vec![DeterministicPenaltyFace::Zero; design.penalties.len()];
    let mut restricted_certification = false;
    for (penalty_index, block) in design.penalties.iter().enumerate() {
        let r = block.col_range.clone();
        // Classify every face against the ONE exact coefficient certified by
        // the full design. Asking whether each penalty null space can reproduce
        // the response independently is not closed under intersection when X
        // has aliased coefficient representations: two different restricted
        // coefficients can each fit y even though no coefficient satisfies
        // both restrictions. The full-design coefficient is the common witness
        // every infinite face must annihilate.
        let beta_local = beta.slice(ndarray::s![r.clone()]);
        let penalty_beta = block.local.dot(&beta_local);
        let roundoff = (r.len().max(1) as f64) * f64::EPSILON;
        let gamma = roundoff / (1.0 - roundoff);
        let annihilates = penalty_beta.iter().enumerate().all(|(row, &value)| {
            let operand_scale = block
                .local
                .row(row)
                .iter()
                .zip(beta_local.iter())
                .map(|(&penalty, &coefficient)| (penalty * coefficient).abs())
                .sum::<f64>();
            value.is_finite() && value.abs() <= gamma * operand_scale
        });
        // The dot-product bound above prices only the rounding of `S_k β`, not
        // the error β carries from its normal-equation solve. On a square,
        // ill-conditioned design (`n = p`, #2355) that solve error alone can
        // exceed the bound, so an exact line reports a roughness penalty that
        // does not annihilate it and the fit interpolates at EDF = p. Uniqueness
        // of β is certified above (full column rank on the positive-weight
        // support), so the response is reproduced on `null(S_k)` if and only if
        // β itself lies there: a certified restricted solve is then an exact
        // annihilation witness, and aliasing cannot make it disagree with β.
        // The computed null basis is itself rotated by the eigensolver's rounding,
        // amplified by the penalty's spectral gap (#2355: on an exact line at
        // n = p the rotated span alone leaves a residual above the dot-product
        // bound), so the restricted solve prices that rotation.
        let reproduced_on_null_space = !annihilates && {
            let (null_basis, rotation_radius) =
                embedded_penalty_null_basis(p, r.clone(), &block.local).map_err(|reason| {
                    raised_fit_failure(
                        FailureCategory::Numerical,
                        format!(
                            "deterministic Gaussian candidate could not resolve penalty \
                             {penalty_index}'s null space: {reason}"
                        ),
                    )
                })?;
            exact_gaussian_coefficients(
                x,
                &adjusted_response,
                request.weights.as_ref(),
                Some((&null_basis, rotation_radius)),
            )
            .is_some()
        };
        restricted_certification |= reproduced_on_null_space;
        if annihilates || reproduced_on_null_space {
            penalty_faces[penalty_index] = DeterministicPenaltyFace::Infinite;
        }
    }
    // A face certified only by its restricted solve leaves β carrying the
    // full-design solve error in that face's range, while the boundary geometry
    // treats β as lying in every infinite-face null space (its penalty
    // quadratic is exactly zero). Re-solve on the joint tangent space
    // `null(S_infinite)`: uniqueness makes it the same coefficient in exact
    // arithmetic, and a joint solve that does not certify declines the route.
    let beta = if restricted_certification {
        let (infinite_face_penalty, _) =
            joint_infinite_penalty(p, &design.penalties, &penalty_faces);
        let (joint_null_basis, joint_rotation_radius) =
            embedded_penalty_null_basis(p, 0..p, &infinite_face_penalty).map_err(|reason| {
                raised_fit_failure(
                    FailureCategory::Numerical,
                    format!(
                        "deterministic Gaussian candidate could not resolve the joint \
                         infinite-face null space: {reason}"
                    ),
                )
            })?;
        let Some(tangent_beta) = exact_gaussian_coefficients(
            x,
            &adjusted_response,
            request.weights.as_ref(),
            Some((&joint_null_basis, joint_rotation_radius)),
        ) else {
            return Ok(ExactGaussianVerdict::Interior(design));
        };
        tangent_beta
    } else {
        beta
    };

    Ok(ExactGaussianVerdict::Boundary(ExactGaussianBoundary {
        design,
        beta,
        penalty_faces,
    }))
}

/// `S_∞ = Σ_k w_k S_k` over the penalties on their infinite face, and every `w_k`.
///
/// Any positive weights forbid the same directions. One over the largest entry of `S_k` keeps the
/// unit of a covariate out of the rank: the ridge of `x` is the mean square of `x`, and beside
/// 1e16 the penalty of a smooth would be rounding.
fn joint_infinite_penalty(
    p: usize,
    penalties: &[gam_terms::smooth::BlockwisePenalty],
    faces: &[DeterministicPenaltyFace],
) -> (Array2<f64>, Vec<f64>) {
    let mut joint = Array2::<f64>::zeros((p, p));
    let mut weights = vec![1.0; penalties.len()];
    for ((block, face), weight) in penalties.iter().zip(faces).zip(&mut weights) {
        let largest = block.local.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        if *face == DeterministicPenaltyFace::Infinite && largest > 0.0 {
            *weight = largest.recip();
            let r = block.col_range.clone();
            joint.slice_mut(ndarray::s![r.clone(), r]).scaled_add(*weight, &block.local);
        }
    }
    (joint, weights)
}

/// Columns spanning `null(S)` for one block-local PSD penalty embedded in the
/// full `p`-coefficient frame. Every coordinate outside `range` is free; the
/// block's own null directions come from its spectrum at the same relative
/// rank floor `deterministic_gaussian_standard_fit` uses for an infinite face.
///
/// Also returns the radius by which the computed span can be rotated away from
/// the exact null space, `+∞` when the spectrum does not separate the two.
fn embedded_penalty_null_basis(
    p: usize,
    range: std::ops::Range<usize>,
    local: &Array2<f64>,
) -> Result<(Array2<f64>, f64), String> {
    use gam_linalg::faer_ndarray::FaerEigh;
    let symmetric = (local + &local.t().to_owned()) * 0.5;
    let (eigenvalues, eigenvectors) = symmetric
        .eigh(faer::Side::Lower)
        .map_err(|error| format!("penalty spectrum: {error}"))?;
    let largest = eigenvalues
        .iter()
        .fold(0.0_f64, |largest, &value| largest.max(value.abs()));
    let rank_floor = f64::EPSILON * (range.len().max(1) as f64) * largest;
    let null_directions: Vec<usize> = eigenvalues
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| (value <= rank_floor).then_some(index))
        .collect();
    // The eigensolver's backward error sits at the rank floor the null directions
    // are classified at, and by Weyl it moves the weakest penalized eigenvalue by
    // at most that floor. Davis–Kahan then bounds the rotation of the computed
    // null directions away from the exact null space by
    //   floor / (weakest penalized − 2·floor);
    // a gap that does not clear twice the floor leaves the rotation unbounded.
    let weakest_penalized = eigenvalues
        .iter()
        .copied()
        .filter(|&value| value > rank_floor)
        .fold(f64::INFINITY, f64::min);
    let rotation_radius = if weakest_penalized.is_infinite() {
        0.0
    } else if weakest_penalized > 2.0 * rank_floor {
        rank_floor / (weakest_penalized - 2.0 * rank_floor)
    } else {
        f64::INFINITY
    };
    let outside = p - range.len();
    let mut basis = Array2::<f64>::zeros((p, outside + null_directions.len()));
    let mut column = 0usize;
    for coordinate in (0..range.start).chain(range.end..p) {
        basis[[coordinate, column]] = 1.0;
        column += 1;
    }
    for &direction in &null_directions {
        for (offset, coordinate) in range.clone().enumerate() {
            basis[[coordinate, column]] = eigenvectors[[offset, direction]];
        }
        column += 1;
    }
    Ok((basis, rotation_radius))
}

pub(super) fn try_deterministic_gaussian_standard_fit(
    request: &StandardFitRequest<'_>,
) -> Result<GaussianStandardRoute, WorkflowError> {
    if gaussian_response_is_constant(request) {
        return deterministic_gaussian_standard_fit(request, None);
    }
    match exact_gaussian_boundary(request)? {
        ExactGaussianVerdict::Ineligible => Ok(GaussianStandardRoute::Iterative(None)),
        ExactGaussianVerdict::Interior(design) | ExactGaussianVerdict::Undecided(design) => {
            Ok(GaussianStandardRoute::Iterative(Some(design)))
        }
        ExactGaussianVerdict::Boundary(boundary) => {
            deterministic_gaussian_standard_fit(request, Some(boundary))
        }
    }
}
