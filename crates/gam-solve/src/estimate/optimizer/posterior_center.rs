//! The normal law nearest to a curved-link fit's posterior.
//!
//! The mode of a skewed posterior is not its mean, and its curvature there is not the inverse of its
//! covariance: with one event in forty-eight, a mean response averaged over the normal at the mode
//! is half again too large, and a group without events has a spread of hundreds there that its
//! posterior doesn't have. The normal `N(m, Σ)` nearest to the posterior is the one under which the
//! averages say
//!
//! ```text
//! Xᵀ E[u(η)] = S·m,    Σ⁻¹ = Xᵀ E[w(η)] X + S,    η_i ~ N(x_iᵀm + o_i, x_iᵀΣx_i),
//! ```
//!
//! `u` the score of a row and `w` its curvature. Under a canonical link and an unpenalized intercept
//! the averaged means then add up to the response exactly. A separated fit has the Jeffreys prior beside
//! its likelihood, whose averaged gradient and curvature enter both ([`JeffreysPrior`]).

use super::inference::{AcceptedFit, CoefficientCovariance, ModeFactors};
use super::jeffreys_average::{JeffreysPrior, PriorLaw};
use super::*;
use crate::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold;
use crate::model_types::{CovarianceRoots, PosteriorCenter};
use crate::strength_average::{narrowed_root, root_of_the_sum};
use gam_linalg::faer_ndarray::{FaerEigh, FaerSvd, fast_ab, fast_abt, fast_atb};
use gam_linalg::matrix::{DenseDesignOperator, FiniteSignedWeightsView, xt_diag_x_signed};
use gam_linalg::roundoff::accumulation_growth;
use gam_math::probability::normal_pdf;
use gam_problem::EtaFeasibility;
use gam_runtime::resource::MemoryGovernor;

/// A Newton step this short against the posterior's own spread is the last one.
const SETTLED: f64 = 1e-3;

/// A covariance is settled once no variance is farther from its averaged curvature, relative.
const SETTLED_VARIANCE: f64 = 3e-3;

/// The most steps of a covariance. Each leaves a better one, so the last is used in any case.
const VARIANCE_STEPS: usize = 60;

/// The widest linear predictor at the start of the search where its score grows as `e^η`. The average
/// over a law as wide as the mode's can be past the range of `f64`, where a level has no events.
const WIDEST_AT_START: f64 = 2.0;

/// Up to this spread, in units in which a link bends, the nodes of a row are even in `η` whatever its
/// score does.
const EVEN_UP_TO: f64 = 8.0;

/// The nodes of a wide row end this many deviations from its centre.
const WIDE_REACH: f64 = 9.0;

/// Dense matrices of the coefficients' size that are alive at once in the search for a covariance.
const NORMAL_WORKSPACES: usize = 9;

/// The normal nearest to the posterior of an unconstrained fit with a curved mean, `covariance` what
/// the fit formed at the mode.
pub(super) fn posterior_center(
    fit: &AcceptedFit<'_, '_>,
    factors: &ModeFactors,
    covariance: &CoefficientCovariance,
    covariance_scale: f64,
) -> PosteriorCenter {
    let state = fit.state;
    let factor = &factors.transformed;
    let found = row_spreads(fit, factor, covariance.conditional.as_ref(), covariance_scale)
        .map_err(|error| error.to_string())
        .and_then(|spreads| {
            let root = covariance.roots.conditional.as_ref();
            nearest_law(fit, factor, spreads, root, covariance_scale)
        })
        .and_then(|law| {
            let roots = roots_beside(fit, covariance, &law, covariance_scale)?;
            Ok((law.shift, roots))
        });
    match found {
        Ok((shift, roots)) => PosteriorCenter::Shifted { shift, roots },
        Err(reason) => PosteriorCenter::NotFound(format!(
            "no posterior mean can be computed from {}: {reason}",
            evidence(&fit.pirls.likelihood.spec.response, state.y, state.weights)
        )),
    }
}

/// Roots of the covariances of `law` and of its average over the strengths, `None` where those at the
/// mode are near enough.
fn roots_beside(
    fit: &AcceptedFit<'_, '_>,
    published: &CoefficientCovariance,
    law: &NearestLaw<'_>,
    covariance_scale: f64,
) -> Result<Option<CovarianceRoots>, String> {
    let Some([at_mode, root]) = &law.roots else {
        return Ok(None);
    };
    let root = fast_ab(law.qs, root);
    let corrected = match (&published.roots.corrected, &published.factorized_correction) {
        (Some(at_the_mode), _) => Some(match &published.averaged {
            Some(averaged) => averaged.root_about_the_centre(fit, law, covariance_scale)?,
            None => law.carry(at_the_mode)?,
        }),
        (None, Some(correction)) => {
            let factors = &correction.factors;
            let seen = fast_ab(&fast_atb(&factors.narrowing, law.qs), at_mode);
            let narrowed = narrowed_root(&root, &(seen / covariance_scale.sqrt()));
            Some(root_of_the_sum(narrowed * factors.noise.sqrt(), &law.carry(&factors.spread)?))
        }
        // Nothing was smoothed.
        (None, None) if fit.rho.is_empty() => Some(root.clone()),
        (None, None) => None,
    };
    Ok(Some(CovarianceRoots { conditional: Some(root), corrected }))
}

/// The normal nearest to a fit's posterior, beside the one at its mode.
pub(super) struct NearestLaw<'f> {
    qs: &'f Array2<f64>,
    /// The centre less the mode, in the basis of the fit's design.
    pub(super) shift: Array1<f64>,
    /// Roots of the covariances at the mode and here in the transformed basis. `None` where the one at
    /// the mode is near enough, or where there is no memory for the search.
    roots: Option<[Array2<f64>; 2]>,
}

impl<'f> NearestLaw<'f> {
    pub(super) fn at_the_mode(fit: &AcceptedFit<'f, '_>) -> Self {
        let qs = &fit.pirls.reparam_result.qs;
        Self { qs, shift: Array1::zeros(qs.nrows()), roots: None }
    }

    /// [`carried`] from the mode to this law, in the basis of the fit's design.
    pub(super) fn carry(&self, part: &Array2<f64>) -> Result<Array2<f64>, String> {
        match &self.roots {
            Some([mode, here]) => {
                carried(mode, here, &fast_atb(self.qs, part)).map(|part| fast_ab(self.qs, &part))
            }
            None => Ok(part.clone()),
        }
    }
}

/// How the score of a row changes along `η`, which the nodes of its average have to resolve.
#[derive(Clone, Copy)]
enum Bends {
    /// As fast as `e^η`.
    Steeply,
    /// From one straight line to another around `middle`, no turn within much less than a unit of
    /// `per_eta·η`.
    Around { middle: f64, per_eta: f64 },
}

impl Bends {
    /// Those of the logit, and nearly those of every other link without a shape.
    const LOGISTIC: Self = Self::Around { middle: 0.0, per_eta: 1.0 };

    fn of(family: &gam_problem::LikelihoodSpec, link: &InverseLink) -> Self {
        use gam_problem::StandardLink;
        let exponential = matches!(
            family.link,
            InverseLink::Standard(StandardLink::Log | StandardLink::CLogLog | StandardLink::LogLog)
                | InverseLink::LatentCLogLog(_)
        );
        match link {
            // Beside a wall at zero no score grows like that.
            _ if exponential && family.eta_feasibility() == EtaFeasibility::Unrestricted => {
                Self::Steeply
            }
            InverseLink::BetaLogistic(state) => Self::of_logit_beta(state.law()),
            _ => Self::LOGISTIC,
        }
    }

    /// With uneven shapes one unit of `η` can hold hundreds of `x`. With large ones it holds less than
    /// one, and the link bends as slowly as a normal law.
    fn of_logit_beta(law: &gam_math::logit_beta::LogitBeta) -> Self {
        if law.scale() > 1.0 {
            Self::Around { middle: law.middle_of_the_bends(), per_eta: law.scale() }
        } else {
            Self::LOGISTIC
        }
    }
}

/// What the data of a fit amount to, in the unit that limits it.
fn evidence(response: &ResponseFamily, y: ArrayView1<'_, f64>, w: ArrayView1<'_, f64>) -> String {
    let rows = w.iter().filter(|&&weight| weight > 0.0).count();
    let total = y.dot(&w);
    let events = match response {
        ResponseFamily::Binomial => total.min(w.sum() - total),
        ResponseFamily::Poisson | ResponseFamily::NegativeBinomial { .. } => total,
        _ => return format!("{rows} rows"),
    };
    let noun = if events == 1.0 { "event" } else { "events" };
    format!("{} {noun} in {rows} rows", (1e3 * events).round() / 1e3)
}

/// The posterior standard deviation of every training row's linear predictor, zero for a row
/// without weight.
pub(super) fn row_spreads(
    fit: &AcceptedFit<'_, '_>,
    factor: &InferenceHessianFactor,
    conditional: Option<&Array2<f64>>,
    covariance_scale: f64,
) -> Result<Array1<f64>, EstimationError> {
    let x = fit.state.x();
    let mut variance = match conditional {
        Some(covariance) => DenseDesignOperator::quadratic_form_diag(x, covariance)
            .map_err(EstimationError::InvalidInput)?,
        None => {
            let (rows, columns) = (x.nrows(), x.ncols());
            let mut variance = Array1::zeros(rows);
            let chunk = gam_runtime::resource::prediction_chunk_rows(columns, 1, rows);
            for start in (0..rows).step_by(chunk) {
                let end = (start + chunk).min(rows);
                let block = x
                    .try_row_chunk(start..end)
                    .map_err(|error| EstimationError::InvalidInput(error.to_string()))?
                    .dot(&fit.pirls.reparam_result.qs);
                let solved = factor.certified_solve(
                    &fit.pirls.stabilizedhessian_transformed,
                    &block.t().to_owned(),
                    "posterior spread of the training rows",
                )?;
                variance
                    .slice_mut(s![start..end])
                    .assign(&((block * solved.t()).sum_axis(Axis(1)) * covariance_scale));
            }
            variance
        }
    };
    variance.zip_mut_with(&fit.state.weights, |variance, &weight| {
        *variance = if weight > 0.0 { variance.max(0.0).sqrt() } else { 0.0 };
    });
    Ok(variance)
}

/// The normal nearest to the posterior of `fit`, from the spreads of the rows `at_the_mode` and, where
/// there is one, a `root` of the covariance there.
pub(super) fn nearest_law<'f>(
    fit: &AcceptedFit<'f, '_>,
    factor: &InferenceHessianFactor,
    at_the_mode: Array1<f64>,
    root: Option<&Array2<f64>>,
    covariance_scale: f64,
) -> Result<NearestLaw<'f>, String> {
    let (state, pirls) = (fit.state, fit.pirls);
    let (x, qs) = (state.x(), &pirls.reparam_result.qs);
    let penalty = &pirls.reparam_result.e_transformed;
    let link = state.runtime_inverse_link();
    let said = |error: EstimationError| error.to_string();
    let phi = pirls::fixed_glm_dispersion(&pirls.likelihood).map_err(said)?;
    // The slope of the log likelihood itself: a working response divides by a variance that
    // underflows in the tails, where a node of a wide row lies.
    let score = |eta: &Array1<f64>| {
        let rows = pirls::deviance_eta_rows_with_log_measure_scale(
            state.y,
            eta,
            &pirls.likelihood,
            &link,
            state.weights,
            -phi.ln(),
        )?;
        Ok(rows.into_iter().map(|row| -row.eta_score).collect::<Array1<f64>>())
    };
    let mode = pirls.final_eta.to_owned();
    let prior = state.config.firth_bias_reduction.then(|| JeffreysPrior::of(state, &link));
    let prior = prior.transpose().map_err(said)?;
    // The mode's own gradient is zero, so only the change of each score enters.
    let mut score_at_mode = score(&mode).map_err(said)?;
    if let Some(prior) = &prior {
        score_at_mode += &prior.score(&mode).map_err(said)?;
    }
    let weights_at_mode = pirls.finalweights.to_owned();
    let family = &pirls.likelihood.spec;
    let bends = Bends::of(family, &link);
    let steeply = matches!(bends, Bends::Steeply);
    // At a covariance, by its products: its centre, and every row's averaged curvature there.
    let centre = |spread: Array1<f64>,
                  from: Array1<f64>,
                  of_prior: Option<(&JeffreysPrior, &PriorLaw)>,
                  covariance: &dyn Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>| {
        let law = RowLaw::new(spread, bends, family.eta_feasibility());
        shift_to_center(
            from,
            |shift| {
                let center = &mode + &x.dot(&qs.dot(shift));
                let [mut mean, slope] = law.averages(&center, &score)?;
                let bend = match of_prior {
                    Some((prior, law)) => {
                        let (score, bend) = prior.averages(&center, law)?;
                        mean += &score;
                        Some(bend)
                    }
                    None => None,
                };
                let gradient = qs.t().dot(&x.transpose_vector_multiply(&(mean - &score_at_mode)));
                let gradient = (gradient - penalty.t().dot(&penalty.dot(shift))) / covariance_scale;
                Ok((gradient, (law.weights(slope, &weights_at_mode), bend)))
            },
            |(weights, bend), way| {
                let rows = x.dot(&qs.dot(way)) * weights;
                let mut likelihood = qs.t().dot(&x.transpose_vector_multiply(&rows));
                if let (Some((_, law)), Some(bend)) = (of_prior, bend) {
                    likelihood -= &law.along(bend, way);
                }
                (likelihood + penalty.t().dot(&penalty.dot(way))) / covariance_scale
            },
            covariance,
        )
    };
    let solved = |rhs: &Array2<f64>| {
        let label = "the posterior's nearest normal";
        let solved =
            factor.certified_solve(&pirls.stabilizedhessian_transformed, rhs, label)?;
        Ok::<_, EstimationError>(solved * covariance_scale)
    };

    let size = qs.ncols();
    let too_wide = |spread: f64| steeply && spread > WIDEST_AT_START;
    let narrowed = at_the_mode.iter().any(|&spread| too_wide(spread));
    let workspace = MemoryGovernor::global().try_reserve_dense_f64_copies(
        size,
        size,
        NORMAL_WORKSPACES,
        "the search for a posterior's nearest normal",
    );
    let held = match workspace {
        Ok(held) => held,
        Err(refused) if narrowed || prior.is_some() => return Err(refused.to_string()),
        Err(refused) => {
            log::warn!(
                "Predictions average over the covariance at the mode, which is too wide where the \
                 data say little: {refused}"
            );
            let by_solve = |gradient: &Array1<f64>| {
                Ok(solved(&gradient.clone().insert_axis(Axis(1)))?.column(0).to_owned())
            };
            let (shift, _) = centre(at_the_mode, Array1::zeros(size), None, &by_solve)?;
            return Ok(NearestLaw { qs, shift: qs.dot(&shift), roots: None });
        }
    };
    // `Rᵀ Xᵀ W X R` of a root `R` in the basis of the design.
    let information = |weights: &Array1<f64>, seen: &Array2<f64>| {
        let weights = FiniteSignedWeightsView::try_from_array(weights)?;
        let information = xt_diag_x_signed(x, weights)?.to_dense();
        Ok::<_, String>(fast_atb(seen, &fast_ab(&information, seen)))
    };
    // A row without a spread at the mode has no weight or nothing to average.
    let averaged = at_the_mode.mapv(|spread| if spread > 0.0 { 1.0 } else { 0.0 });
    let look = |root: Array2<f64>, from: &Array1<f64>| {
        let seen = fast_ab(qs, &root);
        let variance = DenseDesignOperator::quadratic_form_diag(x, &fast_abt(&seen, &seen))?;
        let spread = variance.mapv(|variance| variance.max(0.0).sqrt()) * &averaged;
        let by_root = |gradient: &Array1<f64>| Ok(root.dot(&root.t().dot(gradient)));
        let of_prior = match &prior {
            Some(prior) => Some((prior, prior.law(qs, &root)?)),
            None => None,
        };
        let of_prior = of_prior.as_ref().map(|(prior, law)| (*prior, law));
        let (shift, (weights, bend)) = centre(spread, from.clone(), of_prior, &by_root)?;
        let bent = penalty.dot(&root);
        let mut ratio = information(&weights, &seen)? + fast_atb(&bent, &bent);
        if let Some(bend) = bend {
            ratio -= &bend;
        }
        Normal::new(root, shift, ratio / covariance_scale)
    };
    let at_mode = match root {
        Some(root) => fast_atb(qs, root),
        None => root_at_mode(
            &pirls.dense_stabilizedhessian_transformed("the posterior's nearest normal").map_err(said)?,
            matches!(factor, InferenceHessianFactor::Identified(_)),
            covariance_scale,
        )?,
    };
    let mut start = at_mode.clone();
    if narrowed {
        // As if each row that is too wide had been observed once, with the width it may start at.
        let told = |spread| if too_wide(spread) { WIDEST_AT_START.powi(-2) } else { 0.0 };
        let ratio = information(&at_the_mode.mapv(told), &fast_ab(qs, &start))?
            + Array2::<f64>::eye(start.ncols());
        start = Normal::new(start, Array1::zeros(size), ratio)?.stepped(1.0);
    }
    let (normal, moved) = nearest_normal(start, look)?;
    drop(held);
    Ok(NearestLaw {
        qs,
        shift: qs.dot(&normal.shift),
        roots: (moved || narrowed).then_some([at_mode, normal.root]),
    })
}

/// `J·B` with `J` the map that takes the law of the root `from` to that of `to`, `J·from = to`.
///
/// What the average over the strengths makes of the law at the mode moves with that law. As a
/// difference it would keep the width of the mode. A level without events can have a deviation of 9
/// there and of 2 here, and an average that leaves a third of the first variance would then leave
/// less than nothing of the second.
fn carried(from: &Array2<f64>, to: &Array2<f64>, part: &Array2<f64>) -> Result<Array2<f64>, String> {
    Ok(fast_ab(to, &fast_ab(&pseudo_inverse(from)?, part)))
}

/// `R⁺` of the `root` of a covariance.
pub(super) fn pseudo_inverse(root: &Array2<f64>) -> Result<Array2<f64>, String> {
    let (Some(left), widths, Some(right)) =
        root.svd(true, true).map_err(|error| format!("{error:?}"))?
    else {
        return Err("a decomposition of a covariance has no directions".to_string());
    };
    let widest = widths.fold(0.0_f64, |widest, &width| widest.max(width));
    let floor = accumulation_growth(root.nrows()) * widest;
    let flat = widths.mapv(|width| if width > floor { width.recip() } else { 0.0 });
    Ok(fast_atb(&(right * &flat.insert_axis(Axis(1))), &left.t()))
}

/// `R` with `R·Rᵀ = scale·H⁻¹`, on the directions that `H` identifies.
fn root_at_mode(hessian: &Array2<f64>, partly: bool, scale: f64) -> Result<Array2<f64>, String> {
    let (curvatures, directions) =
        hessian.eigh(faer::Side::Lower).map_err(|error| format!("{error:?}"))?;
    let floor = if partly { positive_eigenvalue_threshold(&curvatures.to_vec()) } else { 0.0 };
    let known: Vec<usize> = (0..curvatures.len()).filter(|&at| curvatures[at] > floor).collect();
    if known.is_empty() {
        return Err("the fit has no curvature at its mode".to_string());
    }
    let widths: Array1<f64> = known.iter().map(|&at| (scale / curvatures[at]).sqrt()).collect();
    Ok(directions.select(Axis(1), &known) * &widths)
}

/// A normal law with its own centre, and how far its covariance is from settled.
struct Normal {
    /// `R` with `R·Rᵀ = Σ`.
    root: Array2<f64>,
    /// The centre less the mode.
    shift: Array1<f64>,
    /// The averaged curvature over the one that `Σ` is the inverse of, along each of the `turn`.
    ratios: Array1<f64>,
    turn: Array2<f64>,
}

impl Normal {
    /// `ratio` is `Rᵀ(Xᵀ E[w] X + S)R`, the identity where `Σ` is settled.
    fn new(root: Array2<f64>, shift: Array1<f64>, mut ratio: Array2<f64>) -> Result<Self, String> {
        gam_linalg::matrix::symmetrize_in_place(&mut ratio);
        let (ratios, turn) = ratio.eigh(faer::Side::Lower).map_err(|error| format!("{error:?}"))?;
        Ok(Self { root, shift, ratios, turn })
    }

    /// What is left to do along each turn. A curvature may have to grow by many powers of `e`. One
    /// that has to fall may be negative on the average, and falls along a straight line.
    fn gaps(&self) -> Array1<f64> {
        self.ratios.mapv(|ratio| if ratio > 1.0 { ratio.ln() } else { ratio - 1.0 })
    }

    fn distance(&self) -> f64 {
        self.gaps().mapv(|gap| gap * gap).sum().sqrt()
    }

    /// The gaps in the frame of the root, which a step keeps.
    fn residual(&self) -> Array2<f64> {
        (&self.turn * &self.gaps()).dot(&self.turn.t())
    }

    /// The longest step that leaves every curvature positive, a tenth of it at least.
    fn room(&self) -> f64 {
        let lowest = self.ratios.fold(1.0_f64, |lowest, &ratio| lowest.min(ratio));
        if lowest < 1.0 { 0.9 / (1.0 - lowest) } else { f64::INFINITY }
    }

    /// The root after a step of `length`; one is the whole way to the averaged curvature.
    fn stepped(&self, length: f64) -> Array2<f64> {
        let widths = self.ratios.mapv(|ratio| {
            let curvature =
                if ratio > 1.0 { ratio.powf(length) } else { 1.0 + length * (ratio - 1.0) };
            curvature.sqrt().recip()
        });
        fast_abt(&(fast_ab(&self.root, &self.turn) * &widths), &self.turn)
    }
}

/// Steps from the covariance `start·startᵀ` to one that is the inverse of the curvature averaged
/// under it, each with its own centre, and says whether any was taken.
///
/// A wider law may see more curvature or less, so the whole way can be too far or not far enough.
/// A step is as long as the last one turned out to be right, and is taken where it leaves less to do.
fn nearest_normal(
    start: Array2<f64>,
    look: impl Fn(Array2<f64>, &Array1<f64>) -> Result<Normal, String>,
) -> Result<(Normal, bool), String> {
    let at_mode = Array1::zeros(start.nrows());
    let mut normal = look(start, &at_mode)?;
    let (mut length, mut moved) = (1.0_f64, false);
    for _ in 0..VARIANCE_STEPS {
        if normal.gaps().iter().all(|gap| gap.abs() <= SETTLED_VARIANCE) {
            return Ok((normal, moved));
        }
        let mut tried = length.min(normal.room());
        let next = loop {
            let shorter = |next: &Normal| {
                next.distance() < (1.0 - 0.1 * tried.min(1.0)) * normal.distance()
            };
            match look(normal.stepped(tried), &normal.shift) {
                Ok(next) if shorter(&next) => break Some(next),
                _ if tried < 1e-3 => break None,
                _ => tried *= 0.5,
            }
        };
        let Some(next) = next else { break };
        let was = normal.residual();
        let gone = &was - &next.residual();
        let right = tried * (&was * &gone).sum() / (&gone * &gone).sum();
        length = if right > 0.0 { right.clamp(0.25 * tried, 4.0 * tried) } else { tried };
        (normal, moved) = (next, true);
    }
    let left = normal.gaps().fold(0.0_f64, |most, gap| most.max(gap.abs()));
    if left > 0.1 {
        log::warn!(
            "The covariance that predictions average over is not settled: a variance is still off by \
             a factor of about {:.2}.",
            left.exp()
        );
    }
    Ok((normal, moved))
}

/// The displacement at which the gradient of the averaged log posterior vanishes, by Newton's method.
///
/// It starts at `shift`. `averaged` gives that gradient and what its curvature consists of, which is
/// returned beside the displacement, `curvature` the product of the curvature with a direction, and
/// `covariance` that of the law's own.
///
/// The averaged curvature can be many times the law's own along one direction, where a level has no
/// events, and a fraction of it along another, so each step solves for all of them. It shortens the
/// gradient in every metric, and a step that is short enough is therefore always taken. The first one
/// is no longer than one posterior spread: a level without events would otherwise carry the others to
/// where their scores no longer change. The next may be twice as long as the last.
fn shift_to_center<C>(
    mut shift: Array1<f64>,
    averaged: impl Fn(&Array1<f64>) -> Result<(Array1<f64>, C), EstimationError>,
    curvature: impl Fn(&C, &Array1<f64>) -> Array1<f64>,
    covariance: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
) -> Result<(Array1<f64>, C), String> {
    let look_at = |shift: &Array1<f64>| {
        let (gradient, bends) = averaged(shift)?;
        let solved = covariance(&gradient)?;
        let square = gradient.dot(&solved);
        if !square.is_finite() {
            crate::bail_invalid_estim!("the averaged log posterior is not finite");
        }
        Ok((gradient, bends, solved, square.max(0.0).sqrt()))
    };
    let said = |error: EstimationError| error.to_string();
    let (mut gradient, mut bends, mut solved, mut distance) = look_at(&shift).map_err(said)?;
    let mut reach = 1.0_f64;
    loop {
        let NewtonStep { step, width, left } =
            newton_step(gradient, solved, |way| curvature(&bends, way), &covariance).map_err(said)?;
        if width <= SETTLED {
            return Ok((shift + step, bends));
        }
        let mut length = f64::min(1.0, reach / width);
        loop {
            let trial = &shift + &(&step * length);
            match look_at(&trial) {
                // A tenth of what the step would gain on a straight gradient.
                Ok(next) if next.3 < (1.0 - 0.1 * length * (1.0 - left)) * distance => {
                    shift = trial;
                    (gradient, bends, solved, distance) = next;
                    break;
                }
                refused if length * width < SETTLED * SETTLED => {
                    return Err(match refused {
                        Ok(_) => "the averaged log posterior has no maximum near the mode".to_string(),
                        Err(error) => error.to_string(),
                    });
                }
                _ => length *= 0.5,
            }
        }
        reach = f64::max(1.0, 2.0 * length * width);
    }
}

struct NewtonStep {
    step: Array1<f64>,
    /// Its length in the law's own spreads.
    width: f64,
    /// The share of the gradient that it leaves where the curvature stays as it is.
    left: f64,
}

/// The step that `curvature` answers `gradient` with, by conjugate residuals under the law's own
/// `covariance`, `solved` being its product with the gradient. It takes as many of them as there are
/// curvatures that differ from that one's inverse. Each shortens what is left of the gradient, so the
/// step leads towards the centre wherever they stop.
fn newton_step(
    gradient: Array1<f64>,
    solved: Array1<f64>,
    curvature: impl Fn(&Array1<f64>) -> Array1<f64>,
    covariance: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
) -> Result<NewtonStep, EstimationError> {
    let whole = gradient.dot(&solved);
    let mut remaining = whole;
    let mut turned = curvature(&solved);
    let mut bend = solved.dot(&turned);
    let mut step = Array1::<f64>::zeros(gradient.len());
    if bend > 0.0 {
        // The images are products with the inverse covariance, which is not at hand.
        let mut step_image = step.clone();
        let (mut way, mut way_image) = (solved.clone(), gradient.clone());
        let (mut residual, mut solved) = (gradient, solved);
        for _ in 0..2 * step.len() {
            let answered = covariance(&turned)?;
            let length = bend / turned.dot(&answered);
            step.scaled_add(length, &way);
            step_image.scaled_add(length, &way_image);
            residual.scaled_add(-length, &turned);
            solved.scaled_add(-length, &answered);
            remaining = residual.dot(&solved);
            if !(remaining > SETTLED * SETTLED * whole) {
                break;
            }
            let image = curvature(&solved);
            let next = solved.dot(&image);
            if !(next > 0.0) {
                break;
            }
            way = &solved + &(way * (next / bend));
            way_image = &residual + &(way_image * (next / bend));
            turned = image + turned * (next / bend);
            bend = next;
        }
        let square = step.dot(&step_image);
        if !square.is_finite() {
            crate::bail_invalid_estim!("a step towards the posterior's centre is not finite");
        }
        let left = (remaining.max(0.0) / whole).sqrt();
        return Ok(NewtonStep { step, width: square.max(0.0).sqrt(), left });
    }
    // Without a curvature ahead, the law's own spread sets the length.
    Ok(NewtonStep { step: solved, width: whole.max(0.0).sqrt(), left: 0.0 })
}

/// The posterior law of every row's linear predictor around a centre, as nodes at which all rows
/// are evaluated together: the normal one, or the half-line law a prediction averages over
/// ([`gam_math::half_line_normal`]) where the link has a wall at `η = 0`.
struct RowLaw {
    spread: Array1<f64>,
    feasibility: EtaFeasibility,
    /// Where the nodes are even in `asinh(per_eta·(η − middle))`: those two.
    curved: Option<[f64; 2]>,
    /// The distance between two nodes, in standard deviations.
    step: f64,
    /// The nodes on either side of the centre.
    side: i32,
}

impl RowLaw {
    /// The trapezoidal rule. Nodes a standard deviation apart give a smooth average eight digits.
    /// A mean bends over one or two units of `per_eta·η`, which the nodes of a wide row must resolve,
    /// and under `e^η` the mass moves out by the spread itself. A wall cuts the law off within a
    /// standard deviation, the unit in which a mean bends beside it.
    ///
    /// Where no score grows like `e^η`, the nodes of a very wide row are even in the `asinh` of its
    /// distance from the bends instead, and there are fewer of them. A row without a spread enters by
    /// its score at the centre itself.
    fn new(spread: Array1<f64>, bends: Bends, feasibility: EtaFeasibility) -> Self {
        /// At [`WIDE_REACH`] deviations from the bends one deviation is a ninth of a unit of `asinh`.
        const CURVED_STEP: f64 = 0.125;
        let widest = spread.fold(0.0_f64, |widest, &spread| widest.max(spread));
        let walled = feasibility != EtaFeasibility::Unrestricted;
        let (per_eta, curved) = match bends {
            Bends::Steeply => (1.0, None),
            Bends::Around { middle, per_eta } => {
                let wide = !walled && widest * per_eta > EVEN_UP_TO;
                (per_eta, wide.then_some([middle, per_eta]))
            }
        };
        let (step, reach) = match feasibility {
            _ if curved.is_some() => (CURVED_STEP, (WIDE_REACH * widest * per_eta).asinh()),
            EtaFeasibility::Unrestricted => (f64::min(1.0, 1.5 / (widest * per_eta)), 4.5 + widest),
            EtaFeasibility::Positive | EtaFeasibility::Negative => (0.25, 5.5),
        };
        Self { spread, feasibility, curved, step, side: (reach / step).ceil() as i32 }
    }

    /// The curvature of every averaged row, less the `slope` of its score. A row without a spread
    /// keeps the weight it has at the mode.
    fn weights(&self, slope: Array1<f64>, at_mode: &Array1<f64>) -> Array1<f64> {
        ndarray::Zip::from(&slope)
            .and(&self.spread)
            .and(at_mode)
            .map_collect(|&slope, &spread, &weight| if spread > 0.0 { -slope } else { weight })
    }

    /// `E[value(η)]` at every row, and its derivative in the row's centre `m`.
    ///
    /// The derivative is the covariance of the value with `∂ ln p(η; m)/∂m`, the pull of a node, so
    /// it needs no derivative of the value. It is zero for a row without a spread.
    fn averages(
        &self,
        center: &Array1<f64>,
        value: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
    ) -> Result<[Array1<f64>; 2], EstimationError> {
        let inward = match self.feasibility {
            EtaFeasibility::Unrestricted | EtaFeasibility::Positive => 1.0,
            EtaFeasibility::Negative => -1.0,
        };
        let walled = self.feasibility != EtaFeasibility::Unrestricted;
        if let Some(bends) = self.curved {
            return self.averages_of_wide_rows(bends, center, value);
        }
        if walled && center.iter().any(|&eta| inward * eta <= 0.0) {
            crate::bail_invalid_estim!("a linear predictor leaves the domain of the link");
        }
        let reach = self.step * f64::from(self.side);
        let mut sums = Sums::new(center.len());
        for node in -self.side..=self.side {
            let mut eta = center.clone();
            let mut weight = Array1::<f64>::zeros(center.len());
            let mut pull = weight.clone();
            ndarray::Zip::from(&mut eta)
                .and(&mut weight)
                .and(&mut pull)
                .and(&self.spread)
                .par_for_each(|eta, weight, pull, &spread| {
                    let wall = if walled { inward * *eta / spread } else { f64::INFINITY };
                    let mut z = self.step * f64::from(node);
                    if wall < reach {
                        // Midway between two nodes, the rule keeps its order at the wall.
                        z += self.step * (0.5 - wall / self.step).rem_euclid(1.0);
                    }
                    let room = wall + z;
                    if room > 0.0 {
                        *weight = -(-2.0 * wall * room).exp_m1() * normal_pdf(z);
                        *eta += inward * spread * z;
                        if spread > 0.0 {
                            let away =
                                if walled { 2.0 * room / (2.0 * wall * room).exp_m1() } else { 0.0 };
                            *pull = inward * (z + away) / spread;
                        }
                    }
                });
            sums.add(value(&eta)?, &weight, &pull);
        }
        Ok(sums.averages())
    }

    /// The averages where a row is too wide for even nodes. The value bends within a few units of
    /// `per_eta·(η − middle)` around zero and is nearly straight elsewhere, the density bends over the
    /// row's own spread. Nodes that are even in the `asinh` of that resolve both, at any spread.
    fn averages_of_wide_rows(
        &self,
        [middle, per_eta]: [f64; 2],
        center: &Array1<f64>,
        value: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
    ) -> Result<[Array1<f64>; 2], EstimationError> {
        let mut sums = Sums::new(center.len());
        for node in -self.side..=self.side {
            let share = 0.5 + 0.5 * f64::from(node) / f64::from(self.side);
            let mut eta = center.clone();
            let mut weight = Array1::<f64>::ones(center.len());
            let mut pull = Array1::<f64>::zeros(center.len());
            ndarray::Zip::from(&mut eta)
                .and(&mut weight)
                .and(&mut pull)
                .and(&self.spread)
                .par_for_each(|eta, weight, pull, &spread| {
                    if spread > 0.0 {
                        let [low, high] = [-WIDE_REACH, WIDE_REACH]
                            .map(|z| (per_eta * (*eta + z * spread - middle)).asinh());
                        let away = (low + share * (high - low)).sinh();
                        let at = middle + away / per_eta;
                        let z = (at - *eta) / spread;
                        *weight = normal_pdf(z) * away.hypot(1.0);
                        *pull = z / spread;
                        *eta = at;
                    }
                });
            sums.add(value(&eta)?, &weight, &pull);
        }
        Ok(sums.averages())
    }
}

/// The sums over the nodes behind an average and its derivative.
struct Sums {
    total: Array1<f64>,
    mass: Array1<f64>,
    pulled: Array1<f64>,
    pull: Array1<f64>,
}

impl Sums {
    fn new(rows: usize) -> Self {
        let zero = Array1::<f64>::zeros(rows);
        Self {
            total: zero.clone(),
            mass: zero.clone(),
            pulled: zero.clone(),
            pull: zero,
        }
    }

    fn add(&mut self, value: Array1<f64>, weight: &Array1<f64>, pull: &Array1<f64>) {
        let value = value * weight;
        self.pulled += &(&value * pull);
        self.pull += &(weight * pull);
        self.total += &value;
        self.mass += weight;
    }

    fn averages(self) -> [Array1<f64>; 2] {
        let mean = self.total / &self.mass;
        let slope = (self.pulled - &mean * &self.pull) / &self.mass;
        [mean, slope]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::faer_ndarray::FaerCholesky;
    use ndarray::array;

    fn row(value: f64) -> Array1<f64> {
        array![value]
    }

    fn unrestricted(spread: Array1<f64>) -> RowLaw {
        RowLaw::new(spread, Bends::Steeply, EtaFeasibility::Unrestricted)
    }

    fn averages(
        law: &RowLaw,
        center: &Array1<f64>,
        value: impl Fn(f64) -> f64,
    ) -> [Array1<f64>; 2] {
        law.averages(center, |eta| Ok(eta.mapv(&value))).expect("an average")
    }

    /// Intercept-only fits whose posterior is known: the mean response averaged over it is the
    /// mean of the data, for a flat prior on `η`.
    #[test]
    fn an_intercept_reproduces_the_mean_response() {
        // One event in forty-eight, and three counts in ten rows.
        for (rows, mean, logit) in [(48.0, 1.0 / 48.0, true), (10.0, 0.3, false)] {
            let inverse_link = |eta: f64| {
                if logit { 1.0 / (1.0 + (-eta).exp()) } else { eta.exp() }
            };
            let (mode, variance) = if logit {
                (f64::ln(mean / (1.0 - mean)), 1.0 / (rows * mean * (1.0 - mean)))
            } else {
                (f64::ln(mean), 1.0 / (rows * mean))
            };
            let law = unrestricted(row(variance.sqrt()));
            let averaged = |shift: f64| averages(&law, &row(mode + shift), inverse_link);
            let (shift, _) = shift_to_center(
                Array1::zeros(1),
                |shift| {
                    let [found, slope] = averaged(shift[0]);
                    Ok(((mean - found) * rows, slope * rows))
                },
                |weights, way| weights * way,
                |gradient| Ok(gradient * variance),
            )
            .expect("a centre");
            let predicted = averaged(shift[0])[0][0];
            assert!((predicted / mean - 1.0).abs() < 1e-5, "{predicted} against {mean}");
            assert!(averaged(0.0)[0][0] > 1.1 * mean, "at the mode the average is too large");
        }
    }

    /// Along one direction the curvature is a thousandth of the mode's, along another ten thousand
    /// times it. Steps of one length for all would take tens of thousands.
    #[test]
    fn a_centre_is_found_at_any_curvature_and_refused_without_one() {
        let search = |curvatures: Array1<f64>| {
            let looks = std::cell::Cell::new(0);
            let found = shift_to_center(
                Array1::zeros(curvatures.len()),
                |at| {
                    looks.set(looks.get() + 1);
                    Ok((0.5 - &curvatures * at, curvatures.clone()))
                },
                |weights, way| weights * way,
                |step| Ok(step.clone()),
            );
            (found, looks.get())
        };
        let curvatures = array![1e-3, 0.1, 1.0, 1.8, 50.0, 1e4];
        let (found, looks) = search(curvatures.clone());
        for (shift, curvature) in found.expect("a centre").0.iter().zip(&curvatures) {
            assert!((shift * curvature / 0.5 - 1.0).abs() < 1e-2, "{shift} at {curvature}");
        }
        assert!(looks < 30, "{looks} averages");
        let reason = search(array![0.0]).0.expect_err("no centre");
        assert!(reason.contains("no maximum"), "{reason}");
    }

    /// Poisson counts of two levels around a free intercept, `events` in `rows`, under a normal prior
    /// of precision `prior` on each coefficient: the means averaged at the mode and at the centre.
    fn level_means([rows, events, prior]: [Array1<f64>; 3]) -> [Array1<f64>; 2] {
        let x = array![[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]];
        let slope = |at: &Array1<f64>, mean: &Array1<f64>| {
            x.t().dot(&(&events - &(&rows * mean))) - &prior * at
        };
        let mut mode = array![-4.0, 0.0, 0.0];
        let mut covariance = Array2::<f64>::eye(3);
        for _ in 0..30 {
            let mean = x.dot(&mode).mapv(f64::exp);
            let curvature =
                x.t().dot(&Array2::from_diag(&(&rows * &mean)).dot(&x)) + Array2::from_diag(&prior);
            covariance = curvature
                .cholesky(faer::Side::Lower)
                .expect("a positive definite curvature")
                .solve_mat(&Array2::eye(3));
            mode = &mode + &covariance.dot(&slope(&mode, &mean));
        }
        let spread = x.dot(&covariance).dot(&x.t()).diag().mapv(f64::sqrt);
        let law = unrestricted(spread.clone());
        let averaged = |shift: &Array1<f64>| averages(&law, &x.dot(&(&mode + shift)), f64::exp);
        let weights_at_mode = &rows * &x.dot(&mode).mapv(f64::exp);
        let (shift, _) = shift_to_center(
            Array1::zeros(3),
            |shift| {
                let [mean, turned] = averaged(shift);
                let weights = law.weights(-&rows * turned, &weights_at_mode);
                Ok((slope(&(&mode + shift), &mean), weights))
            },
            |weights, way| x.t().dot(&(x.dot(way) * weights)) + &prior * way,
            |gradient| Ok(covariance.dot(gradient)),
        )
        .expect("a centre");
        let [at_mode, found] = [Array1::zeros(3), shift].map(|shift| {
            let [mean, _] = averaged(&shift);
            mean
        });
        [at_mode, found]
    }

    /// 2 events in 100 rows and none in 5, under a prior of deviation 5 on each level. At the mode the
    /// level without events averages 266, at the centre 0.039, and its first step is thousands of
    /// spreads long.
    #[test]
    fn a_level_without_events_has_a_centre_beside_one_with_events() {
        let [at_mode, found] =
            level_means([array![100.0, 5.0], array![2.0, 0.0], array![0.0, 0.04, 0.04]]);
        assert!(at_mode[1] > 100.0, "{at_mode}");
        for (found, wanted) in found.iter().zip([0.01804, 0.0391]) {
            assert!((found / wanted - 1.0).abs() < 1e-2, "{found} against {wanted}");
        }
    }

    /// Outside the domain a step is shortened, and it never ends there.
    #[test]
    fn a_step_stays_in_the_domain() {
        // The centre is at 0.9 and the wall at one; a step at half the curvature passes it.
        let averaged = |at: &Array1<f64>| {
            if at[0] >= 1.0 {
                crate::bail_invalid_estim!("past the wall");
            }
            Ok((row(0.9 - at[0]), row(0.5)))
        };
        let (shift, _) = shift_to_center(
            Array1::zeros(1),
            averaged,
            |weights, way| weights * way,
            |step| Ok(step.clone()),
        )
        .expect("a centre");
        assert!((shift[0] - 0.9).abs() < SETTLED, "{shift}");
    }

    #[test]
    fn averages_match_their_closed_forms() {
        let spread = array![0.0, 0.1, 1.0, 3.0];
        let center = array![0.4, -2.0, 0.3, 1.0];
        let law = unrestricted(spread.clone());
        let [found, slope] = averages(&law, &center, f64::exp);
        for (row, (center, &spread)) in center.iter().zip(&spread).enumerate() {
            let exact = (center + 0.5 * spread * spread).exp();
            assert!((found[row] / exact - 1.0).abs() < 1e-5, "{} against {exact}", found[row]);
            // The average is its own derivative.
            let exact = if spread > 0.0 { exact } else { 0.0 };
            assert!((slope[row] - exact).abs() <= 1e-4 * exact, "{} against {exact}", slope[row]);
        }
        // Beside a wall, on either side of it, and in small units.
        let spread = array![1.0, 1.0, 0.1, 0.0, 200.0];
        let center = array![0.5, 1.7, 0.9, 2.0, 340.0];
        for (feasibility, inward) in
            [(EtaFeasibility::Positive, 1.0), (EtaFeasibility::Negative, -1.0)]
        {
            let law = RowLaw::new(spread.clone(), Bends::LOGISTIC, feasibility);
            let at = |shift: f64| {
                averages(&law, &((&center + &(&spread * shift)) * inward), |eta| inward / eta)
            };
            let [found, slope] = at(0.0);
            let [[above, _], [below, _]] = [at(0.01), at(-0.01)];
            for (row, (&center, &spread)) in center.iter().zip(&spread).enumerate() {
                let exact = gam_math::half_line_normal::inverse_mean_jet(center, spread)[0];
                let found = found[row];
                assert!((found / exact - 1.0).abs() < 5e-3, "{found} against {exact}");
                if spread > 0.0 {
                    let exact = inward * (above[row] - below[row]) / (0.02 * spread);
                    let found = slope[row];
                    assert!((found / exact - 1.0).abs() < 5e-2, "{found} against {exact}");
                }
            }
        }
    }

    /// `E Φ(η) = Φ(m/√(1 + s²))`, and a softplus for a score that grows with the predictor, as the
    /// probit's does. The softplus exceeds `max(η, 0)` by an area of `π²/6` around zero.
    #[test]
    fn a_probability_is_averaged_at_any_spread() {
        let spread = array![0.0, 0.3, 9.0, 40.0, 40.0, 1e3, 1e6];
        let center = array![-0.7, 2.0, -3.0, 0.0, -200.0, 1.5, 2e6];
        let law = RowLaw::new(spread.clone(), Bends::LOGISTIC, EtaFeasibility::Unrestricted);
        let cdf = gam_math::probability::normal_cdf;
        let [means, turned] = averages(&law, &center, cdf);
        let softplus = |eta: f64| eta.max(0.0) + (-eta.abs()).exp().ln_1p();
        let [slopes, _] = averages(&law, &center, softplus);
        for (row, (&center, &spread)) in center.iter().zip(&spread).enumerate() {
            let exact = cdf(center / spread.hypot(1.0));
            assert!((means[row] - exact).abs() < 1e-7 * exact, "{} against {exact}", means[row]);
            if spread > 0.0 {
                let exact = normal_pdf(center / spread.hypot(1.0)) / spread.hypot(1.0);
                let found = turned[row];
                assert!((found - exact).abs() < 1e-6 * exact, "{found} against {exact}");
            }
            if spread >= 40.0 {
                let z = center / spread;
                let ramp = center * cdf(z) + spread * normal_pdf(z);
                let exact = ramp + std::f64::consts::PI.powi(2) / 6.0 * normal_pdf(z) / spread;
                let found = slopes[row];
                assert!((found - exact).abs() < 1e-6 * spread, "{found} against {exact}");
            }
        }
    }

    /// 32 rows without an event, their level a normal with mean `logit 0.2` and deviation 119. At the
    /// mode its predictor has a deviation of tens and an average near a half. The exact posterior
    /// mean is the prior's density over 32 and over its share without events, `2.1e-4`.
    #[test]
    fn a_level_without_events_has_a_small_probability() {
        let (rows, prior_mean, precision) = (32.0, f64::ln(0.25), 119.0_f64.powi(-2));
        let chance = |eta: f64| 1.0 / (1.0 + (-eta).exp());
        let mut mode = prior_mean;
        for _ in 0..200 {
            let p = chance(mode);
            let slope = -rows * p - precision * (mode - prior_mean);
            mode += slope / (rows * p * (1.0 - p) + precision);
        }
        let p = chance(mode);
        let variance = 1.0 / (rows * p * (1.0 - p) + precision);
        let law = RowLaw::new(row(variance.sqrt()), Bends::LOGISTIC, EtaFeasibility::Unrestricted);
        let averaged = |at: f64| averages(&law, &row(at), chance).map(|value| value[0]);
        let looks = std::cell::Cell::new(0);
        let (shift, _) = shift_to_center(
            Array1::zeros(1),
            |shift| {
                looks.set(looks.get() + 1);
                let at = mode + shift[0];
                let [mean, slope] = averaged(at);
                let pull = -rows * mean - precision * (at - prior_mean);
                Ok((row(pull), row(rows * slope + precision)))
            },
            |weights, way| weights * way,
            |gradient| Ok(gradient * variance),
        )
        .expect("a centre");
        assert!(looks.get() < 30, "{} averages", looks.get());
        let ([at_mode, _], [found, _]) = (averaged(mode), averaged(mode + shift[0]));
        assert!(variance > 100.0 && at_mode > 0.2, "{variance}, {at_mode}");
        assert!((1.0e-4..4.0e-4).contains(&found), "{found}");
    }

    /// Under uneven shapes a beta-logistic link turns within a small part of a unit of `η`, and away
    /// from zero. Nodes a deviation apart stepped over the turn, and the slope they gave belonged to
    /// no average.
    #[test]
    fn a_link_that_turns_sharply_is_averaged_where_it_turns() {
        let widths = array![0.03, 0.1, 0.4, 3.0];
        for (epsilon, log_delta) in [(-2.2_f64, -5.3_f64), (-5.07, 1.44), (0.8, -5.3), (3.0, 2.0)] {
            let (a, b) = ((log_delta - epsilon).exp(), (log_delta + epsilon).exp());
            let link = gam_math::logit_beta::LogitBeta::new(a, b);
            // The slope of the log probability of an event.
            let score = |eta: f64| {
                let (event, _, density) = link.log_probabilities(link.standardized(eta));
                link.scale() * (density - event).exp()
            };
            for &width in &widths {
                let bends = Bends::of_logit_beta(&link);
                let law = RowLaw::new(row(width), bends, EtaFeasibility::Unrestricted);
                for center in [-1.0, 0.0, 0.7] {
                    let [mean, slope] = averages(&law, &row(center), score).map(|found| found[0]);
                    let (mut total, mut pulled, mut mass) = (0.0, 0.0, 0.0);
                    for node in -20_000..=20_000 {
                        let z = f64::from(node) / 2_000.0;
                        let part = normal_pdf(z) * score(center + z * width);
                        (total, pulled) = (total + part, pulled + part * z / width);
                        mass += normal_pdf(z);
                    }
                    let (wanted, wanted_slope) = (total / mass, pulled / mass);
                    let what = format!("({epsilon}, {log_delta}), {width} around {center}");
                    assert!((mean / wanted - 1.0).abs() < 1e-3, "{what}: {mean} for {wanted}");
                    let off = (slope - wanted_slope).abs() * width;
                    assert!(off < 1e-3 * wanted, "{what}: a slope of {slope} for {wanted_slope}");
                }
            }
        }
    }

    /// The nearest normal of one level under a normal prior, whose rows all share the predictor `η`:
    /// its mean, its variance, and how many covariances were looked at. `response` gives the total
    /// response less its averaged mean.
    fn nearest_of_a_level(
        [rows, events, prior_mean, precision]: [f64; 4],
        mean: impl Fn(f64) -> f64,
        steeply: bool,
    ) -> [f64; 3] {
        let slope = |at: f64| events - rows * mean(at) - precision * (at - prior_mean);
        let bend = |at: f64| {
            let step = 1e-4;
            precision + rows * (mean(at + step) - mean(at - step)) / (2.0 * step)
        };
        let mut mode = prior_mean;
        for _ in 0..400 {
            mode += (slope(mode) / bend(mode)).clamp(-1.0, 1.0);
        }
        let looks = std::cell::Cell::new(0.0);
        let look = |root: Array2<f64>, from: &Array1<f64>| {
            looks.set(looks.get() + 1.0);
            let variance = root[[0, 0]].powi(2);
            let bends = if steeply { Bends::Steeply } else { Bends::LOGISTIC };
            let law = RowLaw::new(row(variance.sqrt()), bends, EtaFeasibility::Unrestricted);
            let (shift, weights) = shift_to_center(
                from.clone(),
                |shift| {
                    let at = mode + shift[0];
                    let [average, turned] = averages(&law, &row(at), &mean);
                    let pull = events - rows * average[0] - precision * (at - prior_mean);
                    Ok((row(pull), row(rows * turned[0] + precision)))
                },
                |weights, way| weights * way,
                |gradient| Ok(gradient * variance),
            )?;
            Normal::new(root, shift, array![[weights[0] * variance]])
        };
        let width = bend(mode).sqrt().recip();
        let start = array![[if steeply { width.min(WIDEST_AT_START) } else { width }]];
        let (normal, _) = nearest_normal(start, look).expect("a normal");
        [mode + normal.shift[0], normal.root[[0, 0]].powi(2), looks.get()]
    }

    /// Under a log link both equations have closed forms, `E e^η = e^{m + v/2}`: the pull of the
    /// events equals the prior's, and the inverse variance is the prior's precision and the mean. An
    /// average over the law at the mode is past the range of `f64` under the widest prior.
    #[test]
    fn a_rate_has_the_covariance_that_its_averages_say() {
        for prior in [0.5_f64, 2.0, 5.0, 10.0, 40.0] {
            for events in [0.0, 1.0, 10.0] {
                let (rows, prior_mean, precision) = (32.0, f64::ln(0.02), prior.powi(-2));
                let [mean, variance, looks] =
                    nearest_of_a_level([rows, events, prior_mean, precision], f64::exp, true);
                let average = rows * (mean + 0.5 * variance).exp();
                let pull = events - average - precision * (mean - prior_mean);
                assert!(pull.abs() * variance.sqrt() < 1e-2, "{prior}, {events}: a pull of {pull}");
                let settled = variance * (average + precision);
                assert!((settled - 1.0).abs() < 2e-2, "{prior}, {events}: {settled}");
                assert!(looks < 40.0, "{prior}, {events}: {looks} covariances");
            }
        }
    }

    /// A level without events in 32 rows, its prior a normal of deviation 119. At the mode its spread
    /// is tens. Its posterior ends where the rows would have shown an event, so its nearest normal
    /// is narrower, and the average over it is still a small probability.
    #[test]
    fn a_probability_without_events_is_not_as_wide_as_at_its_mode() {
        let chance = |eta: f64| 1.0 / (1.0 + (-eta).exp());
        let (rows, prior_mean, precision) = (32.0, f64::ln(0.25), 119.0_f64.powi(-2));
        let [mean, variance, looks] =
            nearest_of_a_level([rows, 0.0, prior_mean, precision], chance, false);
        // Both equations, by even steps over ten deviations.
        let (mut chances, mut slopes, mut mass) = (0.0, 0.0, 0.0);
        for node in -20_000..=20_000 {
            let z = f64::from(node) / 2_000.0;
            let p = chance(mean + z * variance.sqrt());
            let weight = normal_pdf(z);
            (chances, slopes, mass) = (chances + weight * p, slopes + weight * p * (1.0 - p), mass + weight);
        }
        let pull = -rows * chances / mass - precision * (mean - prior_mean);
        assert!(pull.abs() * variance.sqrt() < 1e-2, "a pull of {pull}");
        let settled = variance * (rows * slopes / mass + precision);
        assert!((settled - 1.0).abs() < 2e-2, "{settled}");
        assert!((1e-5..2e-3).contains(&(chances / mass)), "{}", chances / mass);
        assert!(looks < 40.0, "{looks} covariances");
    }

    /// A level without events has a deviation of 9 at the mode and of 2 under the nearest normal. An
    /// average over the strengths that leaves about a third of the first variance leaves as much of
    /// the second.
    #[test]
    fn a_correction_moves_with_the_law_it_corrects() {
        let at_mode = array![[9.0, 0.0], [0.3, 0.1]];
        let nearest = at_mode.dot(&Array2::from_diag(&array![2.0 / 9.0, 1.0]));
        let average = Array2::from_diag(&array![0.6, 1.1]);
        let corrected = at_mode.dot(&average);
        let found = carried(&at_mode, &nearest, &corrected).expect("a root");
        let gap = (&found - &nearest.dot(&average)).fold(0.0_f64, |most, gap| most.max(gap.abs()));
        assert!(gap < 1e-12, "{found}");
        let variance = |root: &Array2<f64>| root.row(0).dot(&root.row(0));
        assert!(variance(&nearest) + variance(&corrected) - variance(&at_mode) < 0.0);
    }

    /// A curvature that is negative on the average leaves the search with the law it had.
    #[test]
    fn a_covariance_without_a_solution_ends_the_search() {
        let look = |root: Array2<f64>, from: &Array1<f64>| {
            Normal::new(root, from.clone(), array![[-1.0]])
        };
        let (normal, moved) = nearest_normal(array![[2.0]], look).expect("the law it had");
        assert!(!moved && normal.root == array![[2.0]]);
    }

    #[test]
    fn a_refusal_names_the_events() {
        let y = array![0.0, 1.0, 1.0, 1.0, 5.0];
        let w = array![1.0, 1.0, 1.0, 1.0, 0.0];
        for (response, expected) in [
            (ResponseFamily::Binomial, "1 event in 4 rows"),
            (ResponseFamily::Poisson, "3 events in 4 rows"),
            (ResponseFamily::Gamma, "4 rows"),
        ] {
            assert_eq!(evidence(&response, y.view(), w.view()), expected);
        }
    }
}
