//! The joint optimum of an estimated Negative-Binomial `θ` with ρ and β.
//!
//! The two are solved in turn, and accepted only where one inner fit at one
//! `(ρ, θ)` is stationary in all three.

use super::*;
use crate::estimate::rho_domain::ResolvabilityDomain;
use crate::rho_optimizer::{OuterEvalOrder, OuterResult};
use gam_linalg::roundoff::SymmetricAssembly;
use gam_problem::{NegbinRootDisplacementGap, NegbinThetaRootDisplacement};

/// What one round of the alternation found.
pub(super) enum NegbinRound {
    /// The joint optimum, with its inner fit.
    Certified(PirlsResult),
    /// `θ` was moved to its optimum at this round's mode: ρ is searched again.
    ThetaMoved,
}

/// The alternation between the ρ search and `θ`'s conditional likelihood.
pub(super) struct NegbinAlternation {
    rounds: usize,
    limit: usize,
    best: Option<NegbinJointCheckpoint>,
}

impl NegbinAlternation {
    /// At most `limit` rounds, the outer search's own iteration budget.
    pub(super) fn new(limit: usize) -> Self {
        Self {
            rounds: 0,
            limit,
            best: None,
        }
    }

    /// Judge the point a ρ search ended at. The value, the ρ-derivatives and the
    /// inner mode come from one evaluation, so all three certificates describe
    /// one `(ρ, θ, β)`.
    pub(super) fn judge(
        &mut self,
        state: &RemlState<'_>,
        y: ArrayView1<'_, f64>,
        w: ArrayView1<'_, f64>,
        domain: &ResolvabilityDomain,
        outer: &mut OuterResult,
    ) -> Result<NegbinRound, EstimationError> {
        self.rounds += 1;
        let rho = outer.rho.clone();
        let theta = f64::from_bits(state.frozen_negbin_theta.load(Ordering::Relaxed));
        state.reset_outer_seed_state();
        let eval = state.compute_outer_eval_with_order(&rho, OuterEvalOrder::ValueGradientHessian)?;
        let mut fit = state.obtain_eval_bundle(&rho)?.pirls_result.as_ref().clone();
        fit.likelihood = state.config.likelihood.clone().with_negbin_theta(theta);
        let eta = fit.final_eta.to_owned();
        let profile = pirls::negbin_theta_score_and_info(y, &eta, w, theta)?;

        let certificate = outer.criterion_certificate.as_ref();
        // Judged in the box the certificate's own bound was derived in (#2412).
        let rho_residual = crate::rho_optimizer::rail_projected_gradient_norm(
            &rho,
            &eval.gradient,
            Some(&(domain.lower.clone(), domain.upper.clone())),
        );
        let rho_bound = certificate
            .map_or(state.config.reml_convergence_tolerance, |certificate| {
                certificate.stationarity.bound()
            })
            .max(f64::EPSILON);
        let theta_residual = negbin_theta_stationarity_residual(theta, &profile);
        // The residual is a Newton displacement in ln θ at the mode the ρ search
        // handed over, so it resolves no finer than the ρ and β certificates pin
        // that mode (#3349). Every piece of that displacement exists or is named;
        // none is worth zero (#4560).
        let theta_root_displacement = (|| -> Result<f64, NegbinRootDisplacementGap> {
            let score_eta_gradient = pirls::negbin_theta_score_eta_gradient(y, &eta, w, theta)
                .map_err(|_| NegbinRootDisplacementGap::ScoreEtaGradient)?;
            let sensitivity = negbin_theta_root_sensitivity(
                state,
                &fit,
                &rho,
                &score_eta_gradient,
                theta,
                theta * theta * profile.info - theta * profile.score,
            )
            .ok_or(NegbinRootDisplacementGap::RootSensitivity)?;
            // The inner certificate accepts `‖r‖ < tol · natural scale`.
            let tolerance = fit
                .final_kkt_tolerance
                .ok_or(NegbinRootDisplacementGap::InnerKktTolerance)?;
            let mode_displacement =
                sensitivity.mode_gain * tolerance * fit.gradient_natural_scale;
            if rho.is_empty() {
                return Ok(mode_displacement);
            }
            let Ok(Some(hessian)) = eval.hessian.materialize_dense() else {
                return Err(NegbinRootDisplacementGap::RhoCurvature);
            };
            let railed = certificate.map_or(&[][..], |held| held.lambdas_railed.as_slice());
            let judged = crate::penalty_invariance::judged_subspace_basis(
                rho.len(),
                railed,
                state.criterion_invariant_directions(&rho).as_ref(),
            );
            let gain =
                negbin_theta_root_rho_gain(&hessian, judged.as_ref(), &sensitivity.rho_gradient)
                    .ok_or(NegbinRootDisplacementGap::RhoGain)?;
            Ok(mode_displacement + gain * rho_bound)
        })();
        let theta_bound = negbin_theta_joint_bound(theta, &profile, theta_root_displacement);
        // Each coordinate block is certified on its own, and β strictly: a
        // stalled, nearly stationary mode is not a completed joint fit.
        let mode_converged = fit.status.is_converged();
        let rho_certified =
            rho.is_empty() || (certified_optimum(outer) && rho_residual <= rho_bound);
        let theta_certified = theta_bound.is_ok_and(|bound| theta_residual <= bound);
        if rho_certified && theta_certified && mode_converged {
            outer.final_value = eval.cost;
            log::trace!(
                "[OUTER] negative-binomial joint optimum certified after {} round(s)",
                self.rounds
            );
            return Ok(NegbinRound::Certified(fit));
        }

        let theta_ratio = match theta_bound {
            Ok(_) if theta_residual == 0.0 => 0.0,
            Ok(bound) => theta_residual / bound,
            Err(_) => f64::INFINITY,
        };
        let merit = if mode_converged {
            (rho_residual / rho_bound).max(theta_ratio)
        } else {
            f64::INFINITY
        };
        if self.best.as_ref().is_none_or(|best| merit <= best.merit) {
            self.best = Some(NegbinJointCheckpoint {
                merit,
                theta,
                rho,
                rho_residual,
                rho_bound,
                theta_residual,
                theta_score_rounding_band: negbin_theta_score_rounding_band(theta, &profile),
                theta_root_displacement: theta_bound.and(theta_root_displacement),
            });
        }
        if self.rounds >= self.limit.max(1)
            && let Some(best) = self.best.take()
        {
            return Err(EstimationError::NegativeBinomialAlternationDidNotConverge {
                rounds: self.rounds,
                theta_checkpoint: best.theta,
                rho_projected_grad_norm: best.rho_residual,
                rho_stationarity_bound: best.rho_bound,
                theta_score_residual: best.theta_residual,
                theta_score_rounding_band: best.theta_score_rounding_band.unwrap_or(f64::NAN),
                theta_root_displacement: match best.theta_root_displacement {
                    Ok(displacement) => NegbinThetaRootDisplacement::Derived(displacement),
                    Err(gap) => NegbinThetaRootDisplacement::Missing(gap),
                },
                rho_checkpoint: best.rho.to_vec(),
            });
        }

        let next = pirls::estimate_negbin_theta_from_eta(y, &eta, w)?;
        log::debug!(
            "[OUTER] negative-binomial round {} not certified: rho residual {rho_residual:.3e} \
             against {rho_bound:.3e}, theta residual {theta_residual:.3e} against \
             {theta_bound:?}; theta {theta:.6e} -> {next:.6e}",
            self.rounds,
        );
        state
            .frozen_negbin_theta
            .store(next.to_bits(), Ordering::Relaxed);
        state.reset_outer_seed_state();
        Ok(NegbinRound::ThetaMoved)
    }
}

/// Scale-free stationarity residual for the Negative-Binomial conditional ML
/// problem in `tau = log(theta)`. The score is `d log L / d theta`, so the
/// minimization gradient in `tau` is `-theta * score`. A score inside its own
/// rounding band is zero to the arithmetic's resolution; that is the residual of
/// a root and of the Poisson limit alike, and there is no profiling box whose
/// faces would need a multiplier. Otherwise the residual is normalized by the
/// observed log-theta curvature, so it is the Newton displacement still required
/// for theta stationarity rather than an arbitrary percent drift.
fn negbin_theta_stationarity_residual(theta: f64, profile: &pirls::NegbinThetaScore) -> f64 {
    let pirls::NegbinThetaScore { score, info, band } = *profile;
    if !theta.is_finite()
        || theta <= 0.0
        || !score.is_finite()
        || !info.is_finite()
        || !band.is_finite()
    {
        return f64::INFINITY;
    }
    if score.abs() <= band {
        return 0.0;
    }
    let log_theta_gradient = -theta * score;
    let log_theta_curvature = theta * theta * info - theta * score;
    if !log_theta_curvature.is_finite() || log_theta_curvature <= 0.0 {
        return f64::INFINITY;
    }
    // Both numerator and curvature scale linearly with case weights, so their
    // ratio is invariant to objective rescaling. An absolute denominator floor
    // would instead certify flat theta coordinates whenever raw weights happen
    // to be small.
    (log_theta_gradient / log_theta_curvature).abs()
}

/// How the conditional-ML log-theta root `τ*` moves with the quantities the
/// joint certificate resolves only to a band, at frozen theta and the PIRLS
/// mode.
struct NegbinThetaRootSensitivity {
    /// `j_k = dτ*/dρ_k` for every smoothing coordinate.
    rho_gradient: Array1<f64>,
    /// `θ‖H⁻¹ Xᵀ g_η‖₂ / c`: the root displacement per unit of penalized
    /// beta-KKT residual left in the mode.
    mode_gain: f64,
}

/// [`NegbinThetaRootSensitivity`] at the accepted PIRLS mode.
///
/// The root solves `θ·score(θ, η) = 0`, so the implicit-function theorem gives
/// `dτ* = θ·dscore / c`, with `c = θ²·info − θ·score` the log-theta curvature
/// and `dscore = g_ηᵀ X dβ` (`g_η = ∂score/∂η`). The mode moves by
/// `dβ/dρ_k = −H⁻¹ e^{ρ_k} S_k β` (the implicit derivative the IFT warm
/// start extrapolates with) and, for a residual `r` left by the inner solve, by
/// `δβ = −H⁻¹ r`. One solve `u = H⁻¹ Xᵀ g_η` serves both:
/// `j_k = −θ e^{ρ_k} uᵀ S_k β / c`, and `|θ uᵀ r| / c ≤ θ‖u‖‖r‖ / c`.
///
/// `None` whenever that derivative is not the one the mode obeys, or cannot be
/// formed exactly: a Firth-adjusted or inequality-constrained mode moves by a
/// different law, and the penalized Hessian must factor as SPD without a
/// perturbation. The caller then judges theta against its rounding band alone.
fn negbin_theta_root_sensitivity(
    reml_state: &RemlState<'_>,
    pirls: &pirls::PirlsResult,
    rho: &Array1<f64>,
    score_eta_gradient: &Array1<f64>,
    theta: f64,
    curvature: f64,
) -> Option<NegbinThetaRootSensitivity> {
    let penalties = reml_state.canonical_penalties.as_ref();
    if rho.len() != penalties.len()
        || !(theta.is_finite() && theta > 0.0)
        || !(curvature.is_finite() && curvature > 0.0)
        || matches!(pirls.firth, pirls::FirthDiagnostics::Active { .. })
        || pirls.linear_constraints_transformed.is_some()
    {
        return None;
    }
    let rhs = reml_state.x.transpose_vector_multiply(score_eta_gradient);
    let factor = pirls
        .penalized_hessian_transformed
        .factorize(SymmetricAssembly::penalized_gram(
            reml_state.x.nrows(),
            pirls.reparam_result.e_transformed.nrows(),
        ))
        .ok()?;
    // `u` in the frame the Hessian and the KKT residual live in, and `β`, `u`
    // in the original frame the canonical penalties index.
    let (u_solved, beta_original, u_original) = match pirls.coordinate_frame {
        pirls::PirlsCoordinateFrame::OriginalSparseNative => {
            let u = factor.solve(&rhs).ok()?;
            (u.clone(), pirls.beta_transformed.as_ref().clone(), u)
        }
        pirls::PirlsCoordinateFrame::TransformedQs => {
            let qs = &pirls.reparam_result.qs;
            if qs.nrows() != rhs.len() || qs.ncols() != pirls.beta_transformed.len() {
                return None;
            }
            let u = factor.solve(&qs.t().dot(&rhs)).ok()?;
            let u_original = qs.dot(&u);
            (u, qs.dot(pirls.beta_transformed.as_ref()), u_original)
        }
    };
    if beta_original.len() != u_original.len() {
        return None;
    }
    let mut rho_gradient = Array1::<f64>::zeros(rho.len());
    for (k, cp) in penalties.iter().enumerate() {
        let r = &cp.col_range;
        if r.end > beta_original.len() {
            return None;
        }
        let pull = cp.local.dot(&beta_original.slice(ndarray::s![r.start..r.end]));
        let projection = u_original.slice(ndarray::s![r.start..r.end]).dot(&pull);
        rho_gradient[k] = -rho[k].exp() * theta * projection / curvature;
    }
    let mode_gain = theta * u_solved.dot(&u_solved).sqrt() / curvature;
    (rho_gradient.iter().all(|v| v.is_finite()) && mode_gain.is_finite()).then_some(
        NegbinThetaRootSensitivity {
            rho_gradient,
            mode_gain,
        },
    )
}

/// `‖(ZᵀHZ)⁻¹ Zᵀ j‖₂`: how far the theta root can still move per unit of rho
/// gradient the rho certificate leaves unresolved.
///
/// The rho certificate accepts any point whose rail-projected gradient `g`
/// satisfies `‖g‖ ≤ b` on the judged subspace `Z` (railed coordinates and
/// exact criterion invariances removed). To first order such a point sits
/// `Δρ = Z (ZᵀHZ)⁻¹ Zᵀ g` from the exact stationary point, which displaces the
/// theta root by `jᵀΔρ`, and Cauchy–Schwarz bounds that by
/// `‖(ZᵀHZ)⁻¹ Zᵀ j‖₂ · b`. An empty judged subspace (every coordinate railed)
/// leaves nothing free to move. `None` when the judged curvature is not
/// positive definite: there is then no finite displacement to derive.
fn negbin_theta_root_rho_gain(
    hessian: &Array2<f64>,
    judged: Option<&Array2<f64>>,
    root_gradient: &Array1<f64>,
) -> Option<f64> {
    use gam_linalg::faer_ndarray::FaerEigh;

    let n = root_gradient.len();
    if hessian.nrows() != n || hessian.ncols() != n {
        return None;
    }
    let Some(basis) = judged else {
        return Some(0.0);
    };
    if basis.nrows() != n || basis.ncols() == 0 {
        return None;
    }
    if hessian
        .iter()
        .chain(root_gradient.iter())
        .any(|v| !v.is_finite())
    {
        return None;
    }
    let compressed = crate::penalty_invariance::compress_to_judged_subspace(hessian, basis);
    let (eigenvalues, eigenvectors) = compressed.eigh(faer::Side::Lower).ok()?;
    if eigenvalues
        .iter()
        .any(|value| !(value.is_finite() && *value > 0.0))
    {
        return None;
    }
    let projected = basis.t().dot(root_gradient);
    let coefficients = eigenvectors.t().dot(&projected);
    let gain = coefficients
        .iter()
        .zip(eigenvalues.iter())
        .map(|(coefficient, value)| (coefficient / value).powi(2))
        .sum::<f64>()
        .sqrt();
    gain.is_finite().then_some(gain)
}

/// The score's own accumulation band carried into the log-theta Newton
/// displacement, `θ·band / c`: the resolution below which
/// [`negbin_theta_stationarity_residual`] cannot see.
///
/// `None` when the log-theta curvature `c = θ²·info − θ·score` is not finite
/// and positive, or the score band is not finite and non-negative. There is
/// then no displacement for the band to carry into, and no resolution to judge
/// the residual at — which is a refusal, not a zero (#4560).
fn negbin_theta_score_rounding_band(theta: f64, profile: &pirls::NegbinThetaScore) -> Option<f64> {
    let pirls::NegbinThetaScore { score, info, band } = *profile;
    let curvature = theta * theta * info - theta * score;
    (theta.is_finite()
        && theta > 0.0
        && band.is_finite()
        && band >= 0.0
        && curvature.is_finite()
        && curvature > 0.0)
        .then(|| theta * band / curvature)
}

/// The resolution the joint certificate can demand of the theta residual, or
/// the component of it that could not be derived.
///
/// It is [`negbin_theta_score_rounding_band`] plus `root_displacement`: how far
/// the theta root can still sit from where the mode puts it, given the bands
/// the rho and beta certificates leave that mode in (see
/// [`negbin_theta_root_sensitivity`] and [`negbin_theta_root_rho_gain`]). Theta
/// is re-solved at the mode the rho search hands it, so demanding more than
/// those certificates pin the mode to would make an accurate joint point
/// uncertifiable (#3349).
///
/// Neither half is priced at zero when it cannot be derived (#4560). A zero
/// there is not a conservative default: it shrinks the resolution the
/// certificate demands, so the round refuses a point it has no evidence
/// against, and every caller downstream sees a bound that looks measured. The
/// missing component is returned by name instead, and the refusal carries it.
fn negbin_theta_joint_bound(
    theta: f64,
    profile: &pirls::NegbinThetaScore,
    root_displacement: Result<f64, NegbinRootDisplacementGap>,
) -> Result<f64, NegbinRootDisplacementGap> {
    let rounding = negbin_theta_score_rounding_band(theta, profile)
        .ok_or(NegbinRootDisplacementGap::ScoreRoundingBand)?;
    let displacement = root_displacement?;
    if !(displacement.is_finite() && displacement >= 0.0) {
        return Err(NegbinRootDisplacementGap::NonFiniteDisplacement);
    }
    Ok(rounding + displacement)
}

struct NegbinJointCheckpoint {
    merit: f64,
    theta: f64,
    rho: Array1<f64>,
    rho_residual: f64,
    rho_bound: f64,
    theta_residual: f64,
    /// The score's own rounding band, where it has one.
    theta_score_rounding_band: Option<f64>,
    /// The root displacement beside it, or the first missing component of the
    /// two ([`negbin_theta_joint_bound`], #4560).
    theta_root_displacement: Result<f64, NegbinRootDisplacementGap>,
}

#[cfg(test)]
mod negative_binomial_joint_certificate_tests {
    use super::{negbin_theta_root_rho_gain, negbin_theta_stationarity_residual};
    use crate::penalty_invariance::judged_subspace_basis;
    use crate::pirls::{
        NegbinThetaScore, negbin_theta_score_and_info, negbin_theta_score_eta_gradient,
    };
    use ndarray::array;

    fn profile(score: f64, info: f64, band: f64) -> NegbinThetaScore {
        NegbinThetaScore { score, info, band }
    }

    #[test]
    fn theta_residual_is_the_log_scale_newton_displacement() {
        let theta: f64 = 2.0;
        let score: f64 = 3.0;
        let info: f64 = 5.0;
        let expected = (theta * score).abs() / (theta * theta * info - theta * score);
        assert_eq!(
            negbin_theta_stationarity_residual(theta, &profile(score, info, 0.0)),
            expected
        );
        let weight_scale = 1.0e-9;
        let scaled = negbin_theta_stationarity_residual(
            theta,
            &profile(weight_scale * score, weight_scale * info, 0.0),
        );
        assert!(
            (scaled - expected).abs() <= 8.0 * f64::EPSILON * expected.max(1.0),
            "the theta certificate must be invariant to uniform case-weight scaling: {scaled} vs {expected}"
        );
    }

    /// There is no profiling box and so no bound multiplier: the residual is zero
    /// exactly when the score is inside its own rounding band, on either side
    /// (#2469).
    #[test]
    fn theta_residual_is_zero_only_inside_the_score_band() {
        assert_eq!(
            negbin_theta_stationarity_residual(2.0, &profile(1.0e-12, 5.0, 2.0e-12)),
            0.0
        );
        assert_eq!(
            negbin_theta_stationarity_residual(2.0, &profile(-1.0e-12, 5.0, 2.0e-12)),
            0.0
        );
        assert!(negbin_theta_stationarity_residual(2.0, &profile(3.0e-12, 5.0, 2.0e-12)) > 0.0);
        assert!(negbin_theta_stationarity_residual(2.0, &profile(-3.0e-12, 5.0, 2.0e-12)) > 0.0);
    }

    #[test]
    fn theta_residual_rejects_invalid_curvature_or_coordinates() {
        assert!(
            negbin_theta_stationarity_residual(f64::NAN, &profile(0.0, 1.0, 0.0)).is_infinite()
        );
        assert!(negbin_theta_stationarity_residual(1.0, &profile(1.0, 0.0, 0.0)).is_infinite());
        assert!(negbin_theta_stationarity_residual(1.0, &profile(2.0, 1.0, 0.0)).is_infinite());
        assert!(
            negbin_theta_stationarity_residual(1.0, &profile(1.0e-3, 1.0, f64::NAN)).is_infinite()
        );
    }

    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() <= 64.0 * f64::EPSILON * expected.abs().max(1.0)
    }

    /// With no rail and no invariance the gain is `‖H⁻¹ j‖₂`, coupled
    /// curvature included.
    #[test]
    fn rho_gain_is_the_curvature_weighted_root_gradient() {
        let diagonal = array![[2.0, 0.0], [0.0, 4.0]];
        let judged = judged_subspace_basis(2, &[], None);
        let gain = negbin_theta_root_rho_gain(&diagonal, judged.as_ref(), &array![1.0, 2.0])
            .expect("positive-definite curvature");
        assert!(close(gain, 0.5_f64.sqrt()), "{gain}");

        let coupled = array![[3.0, 1.0], [1.0, 2.0]];
        let j: ndarray::Array1<f64> = array![1.0, -2.0];
        // H⁻¹ = [[2, -1], [-1, 3]] / 5.
        let solved = array![(2.0 * j[0] - j[1]) / 5.0, (-j[0] + 3.0 * j[1]) / 5.0];
        let expected = solved.dot(&solved).sqrt();
        let gain = negbin_theta_root_rho_gain(&coupled, judged.as_ref(), &j)
            .expect("positive-definite curvature");
        assert!(close(gain, expected), "{gain} vs {expected}");
    }

    /// A railed coordinate is not free to move, so its root sensitivity grants
    /// nothing; with every coordinate railed the gain is exactly zero.
    #[test]
    fn rho_gain_excludes_railed_coordinates() {
        let hessian = array![[2.0, 0.0], [0.0, 4.0]];
        let judged = judged_subspace_basis(2, &[1], None);
        let gain = negbin_theta_root_rho_gain(&hessian, judged.as_ref(), &array![1.0, 100.0])
            .expect("positive-definite judged curvature");
        assert!(close(gain, 0.5), "{gain}");
        assert_eq!(
            negbin_theta_root_rho_gain(&hessian, None, &array![1.0, 100.0]),
            Some(0.0)
        );
    }

    /// Without positive-definite judged curvature there is no finite
    /// displacement to derive, so no gain is granted.
    #[test]
    fn rho_gain_refuses_curvature_that_is_not_positive_definite() {
        let judged = judged_subspace_basis(2, &[], None);
        let j = array![1.0, 1.0];
        for hessian in [
            array![[1.0, 0.0], [0.0, 0.0]],
            array![[1.0, 2.0], [2.0, 1.0]],
            array![[f64::NAN, 0.0], [0.0, 1.0]],
        ] {
            assert_eq!(
                negbin_theta_root_rho_gain(&hessian, judged.as_ref(), &j),
                None
            );
        }
        assert_eq!(
            negbin_theta_root_rho_gain(&array![[1.0]], judged.as_ref(), &j),
            None
        );
    }

    /// `∂score/∂η` against a central difference of the profile score itself.
    #[test]
    fn theta_score_eta_gradient_matches_the_profile_score() {
        let y = array![0.0, 3.0, 7.0, 1.0];
        let weights = array![1.0, 2.0, 0.5, 0.0];
        let eta = array![0.2, 1.1, 1.9, -0.4];
        let theta = 1.7;
        let gradient =
            negbin_theta_score_eta_gradient(y.view(), &eta, weights.view(), theta).expect("valid");
        let step = 1.0e-5;
        for i in 0..eta.len() {
            let mut up = eta.clone();
            let mut down = eta.clone();
            up[i] += step;
            down[i] -= step;
            let score = |at: &ndarray::Array1<f64>| {
                negbin_theta_score_and_info(y.view(), at, weights.view(), theta)
                    .expect("valid")
                    .score
            };
            let difference = (score(&up) - score(&down)) / (2.0 * step);
            // Central-difference truncation `h²|f'''|/6 ~ 1e-11` and
            // cancellation `ε|score|/h ~ 1e-11` on these O(1) rows.
            assert!(
                (gradient[i] - difference).abs() <= 1.0e-9 * difference.abs().max(1.0),
                "row {i}: {} vs {difference}",
                gradient[i]
            );
        }
        assert_eq!(gradient[3], 0.0);
    }
}

#[cfg(test)]
mod negbin_theta_joint_bound_4560_tests {
    use super::{
        NegbinRootDisplacementGap, negbin_theta_joint_bound, negbin_theta_score_rounding_band,
        pirls::NegbinThetaScore,
    };

    const THETA: f64 = 2.0;
    /// `theta = 2`, `score = 0`, `info = 1` give the log-theta curvature
    /// `theta^2*info - theta*score = 4`, so the rounding band is
    /// `theta*band/c = 2*0.5/4`. Every value here is a dyadic rational, so the
    /// arithmetic is exact in binary and the assertions are equalities.
    const ROUNDING: f64 = 0.25;

    fn profile() -> NegbinThetaScore {
        NegbinThetaScore {
            score: 0.0,
            info: 1.0,
            band: 0.5,
        }
    }

    /// #4560 positive control: with both halves in hand the resolution is
    /// exactly their sum. Without this, "the bound is an error" could mean the
    /// bound is never formed at all.
    #[test]
    fn a_derived_displacement_is_added_to_the_score_rounding_band() {
        assert_eq!(
            negbin_theta_score_rounding_band(THETA, &profile()),
            Some(ROUNDING)
        );
        assert_eq!(
            negbin_theta_joint_bound(THETA, &profile(), Ok(0.75)),
            Ok(ROUNDING + 0.75)
        );
        // A displacement of exactly zero is derived, not missing: an empty rho
        // block and a mode band of zero both produce it legitimately.
        assert_eq!(
            negbin_theta_joint_bound(THETA, &profile(), Ok(0.0)),
            Ok(ROUNDING)
        );
    }

    /// #4560: each call withholds exactly one component, and the bound carries
    /// that component out by name. Pricing it at zero instead would leave the
    /// bound at `ROUNDING`, which a residual between `ROUNDING` and
    /// `ROUNDING + displacement` would then fail — refusing a point the
    /// certificate has no evidence against, and saying nothing about why.
    #[test]
    fn a_withheld_component_is_named_rather_than_priced_at_zero() {
        for gap in [
            NegbinRootDisplacementGap::ScoreEtaGradient,
            NegbinRootDisplacementGap::RootSensitivity,
            NegbinRootDisplacementGap::InnerKktTolerance,
            NegbinRootDisplacementGap::RhoCurvature,
            NegbinRootDisplacementGap::RhoGain,
        ] {
            assert_eq!(
                negbin_theta_joint_bound(THETA, &profile(), Err(gap)),
                Err(gap),
                "the missing component must reach the caller by name"
            );
        }
        // The other half, withheld on its own: the displacement is in hand, but
        // a zero log-theta curvature leaves the score's band carrying into no
        // Newton displacement, so there is no resolution at all.
        let flat = NegbinThetaScore {
            score: 0.0,
            info: 0.0,
            band: 0.5,
        };
        assert_eq!(negbin_theta_score_rounding_band(THETA, &flat), None);
        assert_eq!(
            negbin_theta_joint_bound(THETA, &flat, Ok(0.75)),
            Err(NegbinRootDisplacementGap::ScoreRoundingBand)
        );
    }

    /// #4560: a displacement that is not a finite, non-negative number is its
    /// own refusal. Folding it to zero was the defect, because that silently
    /// tightened the resolution instead of reporting the failed assembly.
    #[test]
    fn a_non_finite_or_negative_displacement_refuses_instead_of_folding_to_zero() {
        for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1.0] {
            assert_eq!(
                negbin_theta_joint_bound(THETA, &profile(), Ok(value)),
                Err(NegbinRootDisplacementGap::NonFiniteDisplacement),
                "a displacement of {value} must refuse"
            );
        }
    }
}
