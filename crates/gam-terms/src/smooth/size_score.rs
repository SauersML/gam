//! How well one size of a smooth explains its working data, over the strength of its penalty.
//!
//! [`super::bspline_size`] scores an open B-spline from its banded rows. Every other smooth with one
//! penalty on its shape is scored here, from its realized design: a Cholesky factor and an
//! eigendecomposition take the Gram matrix `G` of the weighted rows and the penalty `S` to one
//! diagonal, `diag(g)` and `diag(s)`. After that a strength costs `O(p)`, and
//!
//! `ln|G + λS| − ln|λS|₊ = Σ ln(1 + g/(λs)) + ln|NᵀWN|`
//!
//! over the penalized directions, for a flat prior on the unpenalized functions `N`. Nested sizes
//! have the same `N`, so its Gram matrix is a constant that no comparison of them sees.

use super::{TermCollectionDesign, WorkingData};
use crate::basis::{BasisError, PenaltySource};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::matrix::LinearOperator;
use gam_linalg::triangular::{forward_substitution_lower_matrix, forward_substitution_lower_vector};
use gam_problem::log_gradient_resolution;
use ndarray::{Array2, s};
use rayon::prelude::*;

/// The strengths that are scored together: a banded model finds them in one sweep over its
/// coefficients, in the lanes of a vector register.
pub(super) const LANES: usize = 4;

/// One number for each of those strengths.
pub(super) type Lanes = [f64; LANES];

/// The evidence of one size at one `ρ = ln λ`, with the quantities whose
/// monotonicity in `ρ` bounds its slope between two points.
#[derive(Clone, Copy)]
pub(super) struct Evidence {
    pub(super) rho: f64,
    /// The negative log restricted likelihood, up to a constant all sizes
    /// share.
    pub(super) value: f64,
    /// `tr((G + λS)⁻¹λS)`, increasing in `ρ`.
    pub(super) penalized: f64,
    /// The degrees of freedom of the curve, `tr((G + λS)⁻¹G)`.
    pub(super) free: f64,
    /// `β̂ᵀSβ̂`, decreasing in `ρ`.
    pub(super) roughness: f64,
    /// `φ`: fixed, or profiled and then increasing in `ρ`.
    pub(super) scale: f64,
    /// The weighted squares the curve leaves, with those of its penalty.
    pub(super) misfit: f64,
}

/// One size of a chain against the working data, as a function of `ρ = ln λ`.
pub(super) trait SizeScore: Sync {
    /// The range of `ρ` outside which the penalty is nothing or everything.
    fn range(&self) -> (f64, f64);
    fn penalty_rank(&self) -> f64;
    /// The rows that carry weight.
    fn observations(&self) -> f64;
    /// The evidence at each `ρ` of `rhos`. `None` where the working response leaves no scale to
    /// profile, or the rows do not determine the unpenalized functions.
    fn evidences(&self, rhos: Lanes) -> Option<[Evidence; LANES]>;
    /// The most by which rounding moves [`Evidence::penalized`] at `rho`.
    fn rounding(&self, rho: f64) -> f64;

    /// What a criterion of `n` rows resolves, `1/2n`.
    fn resolution(&self) -> f64 {
        0.5 / self.observations()
    }

    /// The evidence at its least value over `ρ`, to within the resolution.
    fn best_evidence(&self) -> Option<Evidence> {
        self.search().map(|(points, best)| points[best])
    }

    /// The places [`Self::best_evidence`] looks at, and which of them is the best. The
    /// monotone parts of the slope `½[λβ̂ᵀSβ̂/φ + tr((G + λS)⁻¹λS) − rank S]` bound
    /// it on a cell from the cell's two ends, so a cell is dropped once it provably
    /// holds nothing better and cut into equal parts otherwise, as many as leave no lane
    /// idle. The slope is at least `−½ rank S`, so a cell narrower than twice the
    /// resolution over that rank is always dropped.
    fn search(&self) -> Option<(Vec<Evidence>, usize)> {
        let penalty_rank = self.penalty_rank();
        let slope = |lambda_at: &Evidence, curve_at: &Evidence, penalized: f64| {
            0.5 * (lambda_at.rho.exp() * curve_at.roughness / curve_at.scale + penalized
                - penalty_rank)
        };
        let (low, high) = self.range();
        let step = (high - low) / (LANES - 1) as f64;
        let mut points = self.evidences(std::array::from_fn(|i| low + step * i as f64))?.to_vec();
        let mut cells: Vec<(usize, usize)> = (1..LANES).map(|right| (right - 1, right)).collect();
        loop {
            let least = |best: usize, at: usize| {
                if points[at].value < points[best].value { at } else { best }
            };
            let best = (0..points.len()).fold(0, least);
            let bar = points[best].value - self.resolution();
            cells.retain(|&(left, right)| {
                let (a, b) = (&points[left], &points[right]);
                let width = b.rho - a.rho;
                let least = (a.penalized - self.rounding(a.rho)).max(0.0);
                let most = (b.penalized + self.rounding(b.rho)).min(penalty_rank);
                let floor = (a.value + width * slope(a, b, least).min(0.0))
                    .max(b.value - width * slope(b, a, most).max(0.0));
                floor < bar
            });
            if cells.is_empty() {
                return Some((points, best));
            }
            let cuts = cells.len().next_multiple_of(LANES);
            let mut rhos = Vec::with_capacity(cuts);
            let mut parts = Vec::with_capacity(cells.len() + cuts);
            for (cell, &(left, right)) in cells.iter().enumerate() {
                let inside = cuts / cells.len() + usize::from(cell < cuts % cells.len());
                let step = (points[right].rho - points[left].rho) / (inside + 1) as f64;
                let mut from = left;
                for cut in 1..=inside {
                    let at = points.len() + rhos.len();
                    rhos.push(points[left].rho + step * cut as f64);
                    parts.push((from, at));
                    from = at;
                }
                parts.push((from, right));
            }
            let found = rhos
                .par_chunks_exact(LANES)
                .map(|lanes| self.evidences(std::array::from_fn(|lane| lanes[lane])))
                .collect::<Option<Vec<_>>>()?;
            points.extend(found.into_iter().flatten());
            cells = parts;
        }
    }
}

/// The best evidence of a realized smooth.
#[derive(Clone, Copy, Debug)]
pub struct SmoothScore {
    /// The negative log evidence, up to a constant that nested sizes share.
    pub value: f64,
    /// The least difference of two values that means anything.
    pub resolution: f64,
    /// `ln λ` of the penalty before its normalization.
    pub log_strength: f64,
    /// The degrees of freedom of the smooth with the constant.
    pub edf: f64,
    /// Whether the smooth meets the data ([`WorkingData::is_met_by`]).
    pub met: bool,
}

/// The score of `design`, a constant and one smooth, for `data`. The ridge on the smooth's
/// unpenalized functions is left out, as it is for a B-spline.
///
/// `None` for a smooth with several penalties on its shape, whose strengths one search does not
/// find, and where the rows and the penalty leave a direction open. A ridge on more than the
/// unpenalized functions is a penalty on the shape too: that of a harmonic sphere holds every
/// coefficient.
pub fn smooth_score(
    design: &TermCollectionDesign,
    data: &WorkingData<'_>,
) -> Result<Option<SmoothScore>, BasisError> {
    let Some((model, normalization)) = SpectralModel::new(design, data)? else {
        return Ok(None);
    };
    Ok(model.best_evidence().map(|best| SmoothScore {
        value: best.value,
        resolution: model.resolution(),
        log_strength: best.rho - normalization.ln(),
        edf: best.free,
        met: data.is_met_by(best.misfit),
    }))
}

/// A direction in which the rows and the penalty are diagonal.
struct Direction {
    /// `g`, what the rows say about it.
    seen: f64,
    /// `s`, its penalty.
    bent: f64,
    /// The square of its product with the weighted response.
    moment: f64,
}

struct SpectralModel {
    penalized: Vec<Direction>,
    /// The number of unpenalized functions.
    lines: usize,
    /// The weighted squares of the response that those functions leave.
    spread: f64,
    observations: f64,
    fixed_scale: Option<f64>,
    range: (f64, f64),
    /// The rounding of every `g` and of every `s`.
    errors: [f64; 2],
}

impl SpectralModel {
    /// The model with the normalization of its penalty.
    fn new(
        design: &TermCollectionDesign,
        data: &WorkingData<'_>,
    ) -> Result<Option<(Self, f64)>, BasisError> {
        let ridge = |source: &PenaltySource| matches!(source, PenaltySource::DoublePenaltyNullspace);
        let blocks = design.penalties.iter().zip(&design.penaltyinfo);
        let (ridges, shape): (Vec<_>, Vec<_>) =
            blocks.partition(|(_, info)| ridge(&info.penalty.source));
        let [(penalty, info)] = shape[..] else {
            return Ok(None);
        };
        let size = design.design.ncols();
        // The constant is one of them, and no ridge holds it.
        let lines = size - info.penalty.effective_rank;
        if ridges.iter().any(|(_, ridge)| ridge.penalty.effective_rank >= lines) {
            return Ok(None);
        }
        let weights = data.weights.to_owned();
        let mean = weights.dot(&data.response) / weights.sum();
        let centered = data.response.mapv(|y| y - mean);
        let weighted = &weights * &centered;
        let gram = design.design.diag_xtw_x(&weights).map_err(BasisError::InvalidInput)?;
        let mut bending = Array2::<f64>::zeros((size, size));
        let block = penalty.col_range.clone();
        bending.slice_mut(s![block.clone(), block]).assign(&penalty.local);
        // Each of the two with a mean diagonal of one, so that neither hides the other.
        let [see, bend] = [&gram, &bending].map(|matrix| size as f64 / matrix.diag().sum());
        bending *= bend;
        let Ok(factor) = (&gram * see + &bending).cholesky(Side::Lower) else {
            return Ok(None);
        };
        let lower = factor.lower_triangular();
        let half = forward_substitution_lower_matrix(&lower, &bending);
        let whole = forward_substitution_lower_matrix(&lower, half.t());
        let (shares, axes) = whole
            .eigh(Side::Lower)
            .map_err(|error| BasisError::InvalidInput(error.to_string()))?;
        let moments = design.design.apply_transpose(&weighted);
        let moments = axes.t().dot(&forward_substitution_lower_vector(&lower, &moments));
        let error = size as f64 * f64::EPSILON;
        let free = moments.iter().take(lines).map(|moment| see * moment * moment);
        let spread = weighted.dot(&centered) - free.sum::<f64>();
        let penalized: Vec<Direction> = shares
            .iter()
            .zip(&moments)
            .skip(lines)
            .map(|(&share, moment)| Direction {
                seen: if 1.0 - share > error { (1.0 - share) / see } else { 0.0 },
                bent: share.max(error) / bend,
                moment: moment * moment,
            })
            .collect();
        let known = penalized.iter().filter(|direction| direction.seen > 0.0);
        let even = known.map(|direction| (direction.seen / direction.bent).ln());
        let (least, most) = even
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(least, most), at| (least.min(at), most.max(at)));
        if least > most {
            return Ok(None);
        }
        let model = Self {
            penalized,
            lines,
            spread,
            observations: weights.iter().filter(|weight| **weight > 0.0).count() as f64,
            fixed_scale: data.scale,
            range: (least + log_gradient_resolution(), most - log_gradient_resolution()),
            errors: [error / see, error / bend],
        };
        Ok(Some((model, info.penalty.normalization_scale)))
    }
}

impl SpectralModel {
    fn evidence(&self, rho: f64) -> Option<Evidence> {
        let strength = rho.exp();
        let (mut misfit, mut log_det) = (self.spread, 0.0);
        let (mut penalized, mut roughness) = (0.0, 0.0);
        for &Direction { seen, bent, moment } in &self.penalized {
            let (held, whole) = (strength * bent, seen + strength * bent);
            misfit -= moment / whole;
            log_det += (seen / held).ln_1p();
            penalized += held / whole;
            roughness += bent * moment / (whole * whole);
        }
        let freedom = self.observations - self.lines as f64;
        let scale = self.fixed_scale.unwrap_or(misfit / freedom);
        if !(scale > 0.0) {
            return None;
        }
        let misfit_term = match self.fixed_scale {
            Some(scale) => misfit / scale,
            None => freedom * (scale.ln() + 1.0),
        };
        let value = 0.5 * (misfit_term + log_det);
        value.is_finite().then(|| Evidence {
            rho,
            value,
            penalized,
            free: (self.lines + self.penalized.len()) as f64 - penalized,
            roughness,
            scale,
            misfit,
        })
    }
}

impl SizeScore for SpectralModel {
    fn range(&self) -> (f64, f64) {
        self.range
    }

    fn penalty_rank(&self) -> f64 {
        self.penalized.len() as f64
    }

    fn observations(&self) -> f64 {
        self.observations
    }

    fn evidences(&self, rhos: Lanes) -> Option<[Evidence; LANES]> {
        let [a, b, c, d] = rhos.map(|rho| self.evidence(rho));
        Some([a?, b?, c?, d?])
    }

    fn rounding(&self, rho: f64) -> f64 {
        let strength = rho.exp();
        let error = self.errors[0] + strength * self.errors[1];
        self.penalized.iter().map(|at| error / (at.seen + strength * at.bent)).sum()
    }
}
