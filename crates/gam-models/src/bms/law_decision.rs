//! Which law a fit anchors on: score tests of the conditional moments on the marginal-index span, and
//! the decision they lead to.

use super::*;

/// The level of each Rao test of whether the conditional law of the score moves on the marginal-index
/// span (#905). The tests run once over the whole training sample, so a level this small still finds a
/// mean that differs between groups and seldom takes noise for structure.
pub(crate) const AUTO_Z_CONDITIONAL_RAO_ALPHA: f64 = 1.0e-3;

/// What the statistic `D` of a robust score test is read against. `D` cannot exceed the
/// number of rows.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ScoreReference {
    /// [`sign_symmetric_share_law`], which has the same bound: for contributions linear in a
    /// centred response, where no sign is preferred under the null.
    FreeSigns,
    /// The large-sample limit `χ²_{rank Ω̂}`, for all others. A square leans to one side, and
    /// read against the law of free signs its test fires too often. The limit has no bound:
    /// at `D = n` its tail is still above `10⁻³` from 17 directions on 40 rows, so there
    /// the test cannot fire on any data.
    LargeSample,
}

/// The p-value of the heteroskedasticity-robust Rao test that the centred columns `ã(C)` say nothing
/// about the centred response `u`: `s = Σ_i w_i u_i ã(C_i)`, `Ω̂ = Σ_i w_i² u_i² ã(C_i)ã(C_i)ᵀ` and
/// `D = sᵀ Ω̂⁺ s`, read against `reference`. `None` when no direction of the basis is usable.
pub(crate) fn robust_conditional_score_pvalue(
    a_centered: ArrayView2<'_, f64>,
    u: &[f64],
    weights: ArrayView1<'_, f64>,
    reference: ScoreReference,
) -> Result<Option<f64>, String> {
    let n = a_centered.nrows();
    let r = a_centered.ncols();
    if r == 0 || n == 0 {
        return Ok(None);
    }
    if u.len() != n || weights.len() != n {
        return Err(format!(
            "conditional score test length mismatch: rows={n}, u={}, weights={}",
            u.len(),
            weights.len()
        ));
    }
    // The rows of `B` are the contributions `(w_i u_i) ã_i`: `s = Bᵀ1` and `Ω̂ = BᵀB`. A row without a
    // positive weight is zero. `b_ij = (w_i·u_i)·ã_ij` takes three roundings.
    let mut b = a_centered.to_owned();
    for i in 0..n {
        let wi = weights[i];
        let scale = if wi > 0.0 { wi * u[i] } else { 0.0 };
        if scale == 0.0 {
            b.row_mut(i).fill(0.0);
            continue;
        }
        b.row_mut(i).iter_mut().for_each(|value| *value *= scale);
    }
    robust_score_contributions_pvalue(&b, 3, reference)
}

/// The robust score test from the rows' contributions `ψ_i`: `s = Σ_i ψ_i`, `Ω̂ = Σ_i ψ_i ψ_iᵀ`,
/// `D = sᵀ Ω̂⁺ s`, read against `reference`. Contributions that carry the first-order effect of an
/// estimated nuisance make `Ω̂` the variance of the score as it is computed. `row_roundings` bounds the
/// roundings that formed each `ψ_ij`, for the rank cutoff.
///
/// `None` is no evidence either way: no contributions, no usable direction in `Ω̂`, or, for free signs,
/// as many directions as rows, where `D = n` on any data. A value that is not finite is an error.
pub(crate) fn robust_score_contributions_pvalue(
    contributions: &Array2<f64>,
    row_roundings: usize,
    reference: ScoreReference,
) -> Result<Option<f64>, String> {
    let n = contributions.nrows();
    let r = contributions.ncols();
    if r == 0 || n == 0 {
        return Ok(None);
    }
    let s = contributions.sum_axis(ndarray::Axis(0));
    let omega = gam_linalg::faer_ndarray::fast_ata(contributions);
    if !s.iter().all(|v| v.is_finite()) || !omega.iter().all(|v| v.is_finite()) {
        return Err(format!(
            "robust score test over {n} rows and {r} directions: the score or its meat is not \
             finite"
        ));
    }
    // The rank cutoff is the formation band of `Ω̂` against `λ_max(Ω̂) ≥ max_j Ω̂_jj`. Each entry sums `n`
    // products of two factors with `row_roundings` roundings each, so `‖E‖₂ ≤ γ_{n+row_roundings}·tr Ω̂`;
    // `r·ε` is the eigensolver's backward error. With a zero largest diagonal `Ω̂` is zero.
    let omega_max_diagonal = omega.diag().iter().copied().fold(0.0_f64, f64::max);
    if omega_max_diagonal == 0.0 {
        return Ok(None);
    }
    let relative_cutoff = gam_linalg::roundoff::accumulation_growth(n + row_roundings)
        * omega.diag().sum()
        / omega_max_diagonal
        + r as f64 * f64::EPSILON;
    // `fast_ata` accumulates one triangle and mirrors it.
    let (rank, omega_pinv) = gam_linalg::utils::rank_certified_psd_pseudoinverse(
        &omega,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        relative_cutoff,
    )
    .map_err(|e| format!("conditional score test pseudo-inverse failed: {e}"))?;
    if rank == 0 {
        return Ok(None);
    }
    // `D = sᵀΩ̂⁺s` is formed as `‖P1‖²`, `P1 = Ψ Ω̂⁺ s` and `Ψ` the contribution rows:
    // the rank-truncated pseudo-inverse satisfies `Ω̂⁺ Ω̂ Ω̂⁺ = Ω̂⁺` with `Ω̂ = ΨᵀΨ`, so
    // the two agree, and a sum of squares cannot round below zero the way the
    // quadratic form can when `s` lies in `Ω̂`'s discarded null space.
    let projected_ones = contributions.dot(&omega_pinv.dot(&s));
    let d_stat = projected_ones.iter().map(|value| value * value).sum::<f64>();
    if !d_stat.is_finite() {
        return Err(format!(
            "robust score test over {n} rows at rank {rank}: the statistic sᵀΩ⁺s is not finite"
        ));
    }
    let p_value = match reference {
        // The shared survival primitive owns both the direct upper-gamma identity
        // and its exact `Q(a, 0) = 1` boundary.
        ScoreReference::LargeSample => chi_square_sf(d_stat, rank as f64),
        ScoreReference::FreeSigns => {
            // `n − D = ‖1 − P1‖²`, and the leverages `h_i = ψ_iᵀ Ω̂⁺ ψ_i = P_ii`. A row that
            // contributes nothing has no sign.
            let coordinates = gam_linalg::faer_ndarray::fast_ab(contributions, &omega_pinv);
            let (mut rows, mut unexplained, mut spread) = (0_usize, 0.0, 0.0);
            for ((psi, coordinate), &one) in contributions
                .rows()
                .into_iter()
                .zip(coordinates.rows())
                .zip(&projected_ones)
            {
                if psi.iter().all(|&value| value == 0.0) {
                    continue;
                }
                let leverage = psi.dot(&coordinate).clamp(0.0, 1.0);
                rows += 1;
                unexplained += (1.0 - one) * (1.0 - one);
                spread += leverage * (1.0 - leverage);
            }
            let Some([explained_df, unexplained_df]) = sign_symmetric_share_law(rank, rows, spread)
            else {
                return Ok(None);
            };
            let ratio = (d_stat / explained_df) / (unexplained / unexplained_df);
            // A pattern of signs and its mirror image give the same `D`, and there are
            // `2ⁿ` patterns: no outcome is rarer than `2^{1−n}`.
            let rarest = (1.0 - rows as f64).exp2();
            fisher_snedecor_sf(ratio, explained_df, unexplained_df).max(rarest)
        }
    };
    if !p_value.is_finite() {
        return Err(format!(
            "robust score test at rank {rank}: the {reference:?} tail at D = {d_stat:e} is not finite"
        ));
    }
    Ok(Some(p_value))
}

/// The law of the share `D/n` of a robust score test whose contributions `ψ_i` have no preferred sign,
/// as degrees of freedom `[d₁, d₂]`: `D/n ~ Beta(d₁/2, d₂/2)`, which is
/// `(D/d₁)/((n − D)/d₂) ~ F(d₁, d₂)`.
///
/// Flipping signs of rows turns `D = 1ᵀP1` into `εᵀPε` with the same projection `P`, so over
/// independent signs, whatever the sizes of the contributions,
///
/// ```text
/// E D = tr P = r,     Var D = 2 Σ_{i≠j} P_ij² = 2 Σ_i h_i(1 − h_i),   h_i = P_ii.
/// ```
///
/// The Beta law has these two moments and the support `[0, n]`. With equal leverages it is Hotelling's
/// `F(r, n − r)` up to `O(1/n)` in the degrees of freedom, and `χ²_r` once `n ≫ r`. A direction that one
/// row carries alone has `h_i = 1`: it adds exactly one to `D` whatever the data say, and nothing here.
///
/// `rank` is `r`, `rows` the number of rows that contribute, `spread` is `Σ_i h_i(1 − h_i)`. `None`
/// where `D` has no spread, or only two values.
pub(super) fn sign_symmetric_share_law(rank: usize, rows: usize, spread: f64) -> Option<[f64; 2]> {
    let (rank, rows) = (rank as f64, rows as f64);
    // `a + b` of the Beta law, from `Var = m(1 − m)/(a + b + 1)` at the mean `m = r/n`.
    let shapes = rank * (rows - rank) / (2.0 * spread) - 1.0;
    (shapes.is_finite() && shapes > 0.0)
        .then(|| [2.0 * shapes * rank / rows, 2.0 * shapes * (rows - rank) / rows])
}

/// Which latent measures the row kernel of the calling family can evaluate: all that
/// [`build_latent_measure_decision`] has to know of the family. The Bernoulli kernel has an
/// empirical-grid branch; the survival kernel has one (gam#2923) where
/// `anchored_kernel_unavailable_reason` admits it, and the Gaussian closed form elsewhere. A finite law
/// asked of a kernel without one is refused by name (gam#2926).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EmpiricalLatentMeasureSupport {
    /// The caller can evaluate `GlobalEmpirical` and `LocalEmpirical` laws.
    Available,
    /// The caller can only evaluate `LatentMeasureKind::StandardNormal`.
    StandardNormalOnly,
}

/// The latent-measure gate's verdict: the law the kernel will integrate
/// against, the pre-transform applied to z before it reaches that kernel (only
/// the declared conditional location-scale law has one), and the record of
/// which law the fit consumed.
pub(crate) struct LatentMeasureDecision {
    pub(crate) kind: LatentMeasureKind,
    pub(crate) calibration: LatentMeasureCalibration,
    /// The equal-mass compression that made `kind`, exactly when that is a `GlobalEmpirical` law of the
    /// conditionally standardised residual `ζ`. The Murphy-Topel correction (gam#2484) differentiates
    /// the measure in its first stage with it. It is known to the fit only and no part of `kind`, which
    /// is saved and identified by its nodes and weights. A law of the raw score has no first stage.
    pub(crate) empirical_build: Option<empirical_measure_sensitivity::EmpiricalZGridBuild>,
    /// The estimated law under which the anchoring residual of the converged closed form is measured.
    /// Present exactly when `consumed` is a provisional
    /// [`LatentLawConsumed::EstimatedGaussianAdequate`], which is solved again on this law if the
    /// certificate prefers it, or a [`LatentLawConsumed::DeclaredGaussian`] whose score failed the
    /// adequacy screen, which is not.
    pub(crate) certificate_law: Option<EmpiricalZGrid>,
    pub(crate) consumed: LatentLawConsumed,
    /// `Some` exactly when `consumed` is a provisional
    /// [`LatentLawConsumed::EstimatedMovingLaw`]: the held-out laws its
    /// certificate scores at the converged fit, and the full-data law of every
    /// arm a re-solve can anchor on.
    pub(crate) moving_law: Option<Box<moving_law_rule::MovingLawCandidates>>,
}

impl LatentMeasureDecision {
    /// `kind` as the law of the score as given: no calibration, and nothing left
    /// for a certificate to decide.
    pub(crate) fn uncalibrated(kind: LatentMeasureKind, consumed: LatentLawConsumed) -> Self {
        Self {
            kind,
            calibration: LatentMeasureCalibration::None,
            empirical_build: None,
            certificate_law: None,
            consumed,
            moving_law: None,
        }
    }
}

/// Which law of the score a marginal slope anchors on, for both families (gam#2768, gam#2926).
///
/// The default takes the law the score has, on the score's own axis:
///
/// 1. [`estimated_latent_law::conditional_law_evidence`] tests for structure on the marginal-index span;
/// 2. without structure and with a score that passes for `N(0, 1)`, the Gaussian closed form
///    ([`LatentLawConsumed::EstimatedGaussianAdequate`]);
/// 3. without structure otherwise, one finite law ([`LatentLawConsumed::EstimatedGlobal`]);
/// 4. with structure, the location-scale Gaussian law, or the closed form when neither conditional
///    moment moves, compared at the converged fit with the other arms ([`moving_law_rule`],
///    [`LatentLawConsumed::EstimatedMovingLaw`]).
///
/// A caller can also declare the closed form (`LatentMeasureSpec::StandardNormal`). It is refused with
/// a [`LatentLawRefusal`] when the conditional mean or variance moves on the span, because then no one
/// law can be right. A pooled score that fails the adequacy screen is fitted and warned about, with the
/// excess anchoring loss measured at the converged fit. A finite law asked of a kernel that has only
/// the closed form is refused; that is all `support` changes.
pub(crate) fn build_latent_measure_decision(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    measure: LatentMeasureSpec,
    conditioning: Option<ArrayView2<'_, f64>>,
    local_context: Option<&estimated_latent_law::LocalLawContext<'_>>,
    support: EmpiricalLatentMeasureSupport,
    context: &str,
) -> Result<LatentMeasureDecision, String> {
    let refuse_closed_form_only = |requested: &str| -> Result<(), String> {
        if support == EmpiricalLatentMeasureSupport::StandardNormalOnly {
            return Err(LatentLawRefusal::EmpiricalKernelUnavailable {
                context: context.to_string(),
                requested: requested.to_string(),
            }
            .to_string());
        }
        Ok(())
    };
    match measure {
        LatentMeasureSpec::Auto { grid_size } => {
            let evidence =
                estimated_latent_law::conditional_law_evidence(z, weights, conditioning)?;
            if !evidence.law_moves() {
                let adequacy = latent_z_normal_adequacy(z, weights)?;
                if adequacy.passes() {
                    // The screen says nothing directly about the anchoring error,
                    // so the closed form is provisional: the family measures each
                    // row's anchoring residual under this estimated law at the
                    // converged fit, and re-solves on it when that is over
                    // tolerance.
                    let certificate_law = estimated_latent_law::build_empirical_law_on_own_axis(
                        z.view(),
                        weights.view(),
                        grid_size,
                        "estimated latent law",
                    )?;
                    log::debug!(
                        "[{context} latent-z] the conditional law of the score does not move on \
                         the marginal-index span ({}) and the score passes the standard-normal \
                         adequacy screen ({}); fitting the closed-form Gaussian law, to be \
                         certified by its anchoring residual at the converged fit (gam#2926)",
                        evidence.summary(),
                        adequacy.ledger(),
                    );
                    return Ok(LatentMeasureDecision {
                        certificate_law: Some(certificate_law),
                        ..LatentMeasureDecision::uncalibrated(
                            LatentMeasureKind::StandardNormal,
                            LatentLawConsumed::EstimatedGaussianAdequate {
                                evidence,
                                adequacy,
                                residual: None,
                            },
                        )
                    });
                }
                if support == EmpiricalLatentMeasureSupport::StandardNormalOnly {
                    let missing = format!(
                        "the score fails the standard-normal adequacy screen (adequacy ledger, x = \
                         statistic / bound, x<=1 passed: {}), and this configuration's row kernel \
                         evaluates only the closed form",
                        adequacy.ledger()
                    );
                    log::debug!(
                        "[{context} latent-z] fitting the closed form uncertified: {missing} \
                         (gam#2926)"
                    );
                    return Ok(LatentMeasureDecision::uncalibrated(
                        LatentMeasureKind::StandardNormal,
                        LatentLawConsumed::GaussianUncertified {
                            evidence,
                            adequacy: Some(adequacy),
                            certificate: None,
                            missing,
                        },
                    ));
                }
                let grid = estimated_latent_law::build_empirical_law_on_own_axis(
                    z.view(),
                    weights.view(),
                    grid_size,
                    "estimated latent law",
                )?;
                log::debug!(
                    "[{context} latent-z] the conditional law of the score does not move on the \
                     marginal-index span ({}) and the score fails the standard-normal adequacy \
                     check ({}); anchoring on its estimated law of {} nodes, the score on its own \
                     axis (gam#2926)",
                    evidence.summary(),
                    adequacy.ledger(),
                    grid.nodes.len(),
                );
                return Ok(LatentMeasureDecision::uncalibrated(
                    LatentMeasureKind::GlobalEmpirical { grid },
                    LatentLawConsumed::EstimatedGlobal { evidence },
                ));
            }
            if support == EmpiricalLatentMeasureSupport::StandardNormalOnly {
                let missing = format!(
                    "the conditional law of the score moves on the marginal-index span ({}), and \
                     this configuration's row kernel evaluates only the closed form",
                    evidence.summary()
                );
                log::debug!(
                    "[{context} latent-z] fitting the closed form uncertified: {missing} (gam#2926)"
                );
                return Ok(LatentMeasureDecision::uncalibrated(
                    LatentMeasureKind::StandardNormal,
                    LatentLawConsumed::GaussianUncertified {
                        evidence,
                        adequacy: None,
                        certificate: None,
                        missing,
                    },
                ));
            }
            let local = local_context.ok_or_else(|| {
                LatentLawRefusal::LocalLawContextUnavailable {
                    context: context.to_string(),
                    evidence: evidence.clone(),
                }
                .to_string()
            })?;
            // The law moves, so it is chosen among nested arms by the moving-law
            // certificate at the converged fit. The fit starts on the simplest
            // admissible arm that follows a moving mean and variance: the
            // location-scale Gaussian law only if its residual passes the adequacy
            // screen.
            let a_block = conditioning.ok_or_else(|| {
                format!(
                    "{context}: the conditional-law evidence moved without a marginal-index span \
                     to test it on"
                )
            })?;
            let candidates = moving_law_rule::MovingLawCandidates::build(
                z,
                weights,
                a_block,
                local,
                grid_size,
                evidence.clone(),
                context,
            )
            .map_err(|error| error.to_string())?;
            let fitted = candidates.fitted_arm();
            log::debug!(
                "[{context} latent-z] the conditional law of the score moves on the \
                 marginal-index span ({}); fitting the {} law, to be certified against the \
                 other arms ({}) by their cross-fitted excess anchoring loss at the converged \
                 fit (gam#2926)",
                evidence.summary(),
                fitted.label(),
                candidates
                    .arms()
                    .iter()
                    .map(|arm| arm.label())
                    .collect::<Vec<_>>()
                    .join(", "),
            );
            let mut decision = candidates
                .decision_for(fitted, None)
                .map_err(|error| error.to_string())?;
            decision.moving_law = Some(Box::new(candidates));
            Ok(decision)
        }
        LatentMeasureSpec::StandardNormal => {
            let evidence =
                estimated_latent_law::conditional_law_evidence(z, weights, conditioning)?;
            if evidence.mean_or_variance_moves() {
                return Err(LatentLawRefusal::GaussianConditionalMomentsMove {
                    context: context.to_string(),
                    evidence,
                }
                .to_string());
            }
            let adequacy = latent_z_normal_adequacy(z, weights)?;
            if adequacy.passes() {
                return Ok(LatentMeasureDecision::uncalibrated(
                    LatentMeasureKind::StandardNormal,
                    LatentLawConsumed::DeclaredGaussian {
                        evidence,
                        adequacy: None,
                        residual: None,
                        uncertified: None,
                    },
                ));
            }
            // The screen's bounds are fixed tolerances and say nothing about what a declaration costs:
            // they reject exact Gaussian scores at small n and harmless departures at large n. So a
            // failed screen does not refuse it. The family measures the excess anchoring loss `D̂` under
            // the estimated law at the converged fit, and warns with both.
            let certificate_law = estimated_latent_law::build_empirical_law_on_own_axis(
                z.view(),
                weights.view(),
                DEFAULT_EMPIRICAL_LATENT_GRID_SIZE,
                "estimated latent law",
            )?;
            log::debug!(
                "[{context} latent-z] the Gaussian latent law was declared, and the score fails \
                 the standard-normal adequacy screen (adequacy ledger, x = statistic / bound, \
                 x<=1 passed: {}); fitting the declared closed form, whose estimated excess \
                 anchoring loss is measured at the converged fit (gam#2926)",
                adequacy.ledger(),
            );
            Ok(LatentMeasureDecision {
                certificate_law: Some(certificate_law),
                ..LatentMeasureDecision::uncalibrated(
                    LatentMeasureKind::StandardNormal,
                    LatentLawConsumed::DeclaredGaussian {
                        evidence,
                        adequacy: Some(adequacy),
                        residual: None,
                        uncertified: None,
                    },
                )
            })
        }
        LatentMeasureSpec::GlobalEmpirical { grid_size } => {
            refuse_closed_form_only("latent_measure=\"global-empirical\"")?;
            let grid = estimated_latent_law::build_empirical_law_on_own_axis(
                z.view(),
                weights.view(),
                grid_size,
                "global-empirical latent law",
            )?;
            Ok(LatentMeasureDecision::uncalibrated(
                LatentMeasureKind::GlobalEmpirical { grid },
                LatentLawConsumed::RequestedGlobalEmpirical,
            ))
        }
        LatentMeasureSpec::ConditionalLocationScale { grid_size } => {
            refuse_closed_form_only("latent_measure=\"conditional-location-scale\"")?;
            let a_block = conditioning.ok_or_else(|| {
                LatentLawRefusal::LocationScaleSpanUnavailable {
                    context: context.to_string(),
                }
                .to_string()
            })?;
            let evidence =
                estimated_latent_law::conditional_law_evidence(z, weights, Some(a_block))?;
            match fit_conditional_latent_calibration_if_needed(z, weights, a_block)? {
                Some(cal) => {
                    // The residual law is anchored on as it is, never lowered in
                    // closed form: a two-point residual survives location-scale
                    // correction unchanged in shape, and only a declaration may
                    // make it Gaussian.
                    let zeta = FittedLatentScoreMap::conditional_only(&cal)
                        .calibrate(z.view(), Some(a_block))?;
                    let (kind, build) =
                        build_global_empirical_latent_measure(&zeta, weights, grid_size)?;
                    log::debug!(
                        "[{context} latent-z] declared conditional location-scale law: \
                         basis_ncols={} var_active={} post_mean={:.3e} post_sd={:.3e}; the \
                         residual is anchored on its empirical law (gam#2926)",
                        cal.basis_ncols,
                        !cal.log_var_coeffs.is_empty(),
                        cal.post_mean,
                        cal.post_sd,
                    );
                    Ok(LatentMeasureDecision {
                        kind,
                        calibration: LatentMeasureCalibration::ConditionalLocationScale(cal),
                        empirical_build: Some(build),
                        certificate_law: None,
                        moving_law: None,
                        consumed: LatentLawConsumed::ConditionalLocationScale {
                            calibrated: true,
                            evidence,
                        },
                    })
                }
                None => {
                    let grid = estimated_latent_law::build_empirical_law_on_own_axis(
                        z.view(),
                        weights.view(),
                        grid_size,
                        "conditional location-scale latent law",
                    )?;
                    Ok(LatentMeasureDecision::uncalibrated(
                        LatentMeasureKind::GlobalEmpirical { grid },
                        LatentLawConsumed::ConditionalLocationScale {
                            calibrated: false,
                            evidence,
                        },
                    ))
                }
            }
        }
    }
}

/// The global-empirical latent measure AND the fit-time record of how it was
/// built.
///
/// The two are returned together, never separately: the record is what makes
/// the measure differentiable in the sample it was compressed from (gam#2484),
/// and a record obtained from a second call to the builder would be a record of
/// a second compression.
pub(crate) fn build_global_empirical_latent_measure(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    grid_size: usize,
) -> Result<
    (
        LatentMeasureKind,
        empirical_measure_sensitivity::EmpiricalZGridBuild,
    ),
    String,
> {
    let build = empirical_measure_sensitivity::build_empirical_z_grid_with_alpha(
        z.view(),
        weights.view(),
        grid_size,
        "empirical latent measure",
    )?;
    let measure = LatentMeasureKind::GlobalEmpirical {
        grid: build.grid.clone(),
    };
    measure.validate("empirical latent measure")?;
    Ok((measure, build))
}

#[cfg(test)]
mod tests;
