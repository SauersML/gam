//! How well one size of a smooth explains its working data, over the strength of its penalty.
//!
//! [`super::bspline_size`] scores an open B-spline from its banded rows. Every other smooth with one
//! penalty on its shape is scored here, from its columns: a Cholesky factor and an
//! eigendecomposition take the Gram matrix `G` of the weighted rows and the penalty `S` to one
//! diagonal, `diag(g)` and `diag(s)`. After that a strength costs `O(p)`, and
//!
//! `ln|G + λS| − ln|λS|₊ = Σ ln(1 + g/(λs)) + ln|NᵀWN|`
//!
//! over the penalized directions, for a flat prior on the unpenalized functions `N`. Nested sizes
//! have the same `N`, so its Gram matrix is a constant that no comparison of them sees.
//!
//! The ratios `g/s` do not depend on the coefficients that describe a function. So a smooth is
//! scored in those of its builder, and never gets the ones it would have in a model. A spline that
//! is no more than its kernel is scored from that one ([`super::kernel_score`]), without a design.

use super::kernel_score::KernelSmooth;
use super::{
    LocalSmoothTermBuild, TermCollectionSpec, WorkingData, build_single_local_smooth_term,
    plan_joint_spatial_centers_for_term_blocks, term_collection_has_global_intercept,
};
use crate::basis::{ActivePenalty, BasisError, BasisWorkspace, PenaltySource};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::matrix::{DesignMatrix, LinearOperator};
use gam_linalg::triangular::{
    back_substitution_lower_transpose, forward_substitution_lower_matrix,
    forward_substitution_lower_vector,
};
use gam_problem::log_gradient_resolution;
use ndarray::{Array1, Array2, ArrayView2, s};
use rayon::prelude::*;

/// The strengths that are scored together: a banded model finds them in one sweep over its
/// coefficients, in the lanes of a vector register.
pub(super) const LANES: usize = 4;

/// One number for each of those strengths.
pub(super) type Lanes = [f64; LANES];

/// The bounds of the scale that the weights of working data leave out. Between them it is
/// profiled from the squares that a curve leaves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale {
    least: f64,
    most: f64,
}

impl Scale {
    pub const PROFILED: Self = Self::at_least(0.0);

    pub const fn known(scale: f64) -> Self {
        Self::between(scale, scale)
    }

    pub const fn at_least(least: f64) -> Self {
        Self::between(least, f64::INFINITY)
    }

    pub const fn between(least: f64, most: f64) -> Self {
        Self { least, most }
    }

    /// The scale for rows whose squares say `profiled`.
    pub fn hold(&self, profiled: f64) -> f64 {
        profiled.max(self.least).min(self.most)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Noise {
    pub(super) bounds: Scale,
    /// [`WorkingData::rows`], less the unpenalized functions.
    pub(super) freedom: f64,
}

impl Noise {
    pub(super) fn scale(&self, misfit: f64) -> f64 {
        self.bounds.hold(misfit / self.freedom)
    }

    /// Twice the negative log likelihood that `misfit` leaves, increasing in it.
    pub(super) fn cost(&self, misfit: f64) -> f64 {
        let scale = self.scale(misfit);
        self.freedom * scale.ln() + misfit / scale
    }
}

/// The evidence of one size at one `ρ = ln λ`, with what bounds it between two of them.
#[derive(Clone, Copy)]
pub(super) struct Evidence {
    pub(super) rho: f64,
    /// The negative log restricted likelihood, up to a constant all sizes
    /// share: half of [`Noise::cost`] and of `log_det`.
    pub(super) value: f64,
    /// `ln|G + λS| − ln|λS|₊`, with the prior of the unpenalized functions.
    pub(super) log_det: f64,
    /// `tr((G + λS)⁻¹λS)`, the derivative of `log_det` but for the rank of `S`.
    pub(super) penalized: f64,
    /// The most by which rounding moves `penalized`.
    pub(super) rounding: f64,
    /// The degrees of freedom of the curve, `tr((G + λS)⁻¹G)`.
    pub(super) free: f64,
    /// `λβ̂ᵀSβ̂`, the derivative of `misfit`.
    pub(super) bent: f64,
    /// `φ`, which does not fall with `ρ`.
    pub(super) scale: f64,
    /// The weighted squares the curve leaves, with those of its penalty.
    pub(super) misfit: f64,
}

/// One size of a chain against the working data, as a function of `ρ = ln λ`.
///
/// In the directions that make `G` and `S` diagonal the penalty holds the share
/// `μ = 1/(1 + e^{τ−ρ})` of each, and with constants `m ≥ 0`
///
/// `misfit = m₀ + Σ mμ`, `log_det = Σ ln(1 + e^{τ−ρ})`, `penalized = Σ μ`.
///
/// Nothing here needs those directions. That they exist is what the bounds of
/// [`Self::floor`] rest on.
pub(super) trait SizeScore: Sync {
    /// The range of `ρ` outside which the penalty is nothing or everything.
    fn range(&self) -> (f64, f64);
    fn penalty_rank(&self) -> f64;
    /// [`WorkingData::rows`].
    fn observations(&self) -> f64;
    fn noise(&self) -> Noise;
    /// The evidence at each `ρ` of `rhos`. `None` where the working response leaves no scale to
    /// profile, or the rows do not determine the unpenalized functions.
    fn evidences(&self, rhos: Lanes) -> Option<[Evidence; LANES]>;

    /// What a criterion of `n` rows resolves, `1/2n`.
    fn resolution(&self) -> f64 {
        0.5 / self.observations()
    }

    /// The evidence at its least value over `ρ`, to within the resolution.
    fn best_evidence(&self) -> Option<Evidence> {
        self.search().map(|(points, best)| points[best])
    }

    /// The places [`Self::best_evidence`] looks at, and which of them is the best. A cell is
    /// dropped once it provably holds nothing better ([`Self::floor`]) and cut otherwise, at
    /// two places or more, as many as leave no lane idle.
    fn search(&self) -> Option<(Vec<Evidence>, usize)> {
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
            cells.retain(|&(left, right)| self.floor(&points[left], &points[right]) < bar);
            if cells.is_empty() {
                return Some((points, best));
            }
            let cuts = (2 * cells.len()).next_multiple_of(LANES);
            let mut rhos = Vec::with_capacity(cuts);
            let mut parts = Vec::with_capacity(cells.len() + cuts);
            for (cell, &(left, right)) in cells.iter().enumerate() {
                let inside = cuts / cells.len() + usize::from(cell < cuts % cells.len());
                let mut from = left;
                for rho in self.places(&points[left], &points[right], inside) {
                    let at = points.len() + rhos.len();
                    rhos.push(rho);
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

    /// The degrees of freedom that a strength leaves the curve beside its unpenalized
    /// functions: `log_det` falls by them per unit of `ρ`.
    fn unheld(&self, at: &Evidence) -> f64 {
        self.penalty_rank() - at.penalized
    }

    /// `count` places between `a` and `b`, in ascending order. The first is where the cubic
    /// through both values and slopes is least, or the middle if the evidence does not turn
    /// from falling to rising. Each further one halves the widest gap, so two halve the cell.
    fn places(&self, a: &Evidence, b: &Evidence, count: usize) -> Vec<f64> {
        let [fall, rise] = [a, b].map(|at| 0.5 * (at.bent / at.scale - self.unheld(at)));
        let width = b.rho - a.rho;
        let turn = 3.0 * (a.value - b.value) / width + fall + rise;
        let root = (turn * turn - fall * rise).sqrt();
        let least = b.rho - width * (rise + root - turn) / (rise - fall + 2.0 * root);
        let turns = fall < 0.0 && rise > 0.0 && a.rho < least && least < b.rho;
        let mut places = vec![a.rho, if turns { least } else { 0.5 * (a.rho + b.rho) }, b.rho];
        while places.len() < count + 2 {
            let gap = |right: usize| places[right] - places[right - 1];
            let widest = (2..places.len())
                .fold(1, |widest, right| if gap(right) > gap(widest) { right } else { widest });
            places.insert(widest, 0.5 * (places[widest - 1] + places[widest]));
        }
        places[1..=count].to_vec()
    }

    /// A value the evidence does not fall below between `a` and `b`, the larger of two.
    ///
    /// The first follows `cost` and `log_det` apart. The misfit is a minimum of functions
    /// linear in `λ`, so it lies above its chord in `λ`. `log_det` is convex in `ρ`, so it lies
    /// above its two tangents. Beside each tangent the cost of the chord is convex and has its
    /// least value in closed form.
    ///
    /// The second follows the slopes at the ends with the least curvature `q` between them,
    /// and is what ends the search: it misses the least value by the square of a slope. With
    /// `μ′ = μ(1 − μ)`, `|μ″| ≤ μ′` and `−½μ′ ≤ μ‴ ≤ μ′`, the derivative `P′` of the misfit
    /// changes by no more than a factor `e` per unit of `ρ`, `P″` lies no more than
    /// `½w max P′` below its mean over the width `w`, and that of `penalized` is at least its
    /// rise over `e^w − 1`.
    fn floor(&self, a: &Evidence, b: &Evidence) -> f64 {
        let (width, noise) = (b.rho - a.rho, self.noise());
        let growth = width.exp_m1();
        let steep = self.unheld(a) + a.rounding;
        let flat = (self.unheld(b) - b.rounding).max(0.0);

        // From `a` on, the chord is `a.misfit + pitch (e^t − 1)`.
        let pitch = (b.misfit - a.misfit).max(0.0) / growth;
        let base = a.misfit.min(b.misfit);
        let beside = |tangent: f64, fall: f64, from: f64, to: f64| {
            // Between its bounds the cost grows more slowly than `fall` at every place if there
            // are no more degrees of freedom than that.
            let spare = noise.freedom - fall;
            let profiled =
                if spare > 0.0 { fall * (base - pitch) / (pitch * spare) } else { f64::INFINITY };
            let at_bound = |scale: f64| fall * scale / pitch;
            let turn = profiled.max(at_bound(noise.bounds.least)).min(at_bound(noise.bounds.most));
            let at = |t: f64| 0.5 * (noise.cost(base + pitch * t.exp_m1()) + tangent - fall * t);
            // Where the cost grows more slowly than `fall` throughout there is no turn.
            [from, turn.ln().clamp(from, to), to].map(at).into_iter().fold(f64::INFINITY, f64::min)
        };
        let far = b.log_det + flat * width;
        let meet = if steep > flat {
            ((a.log_det - far) / (steep - flat)).clamp(0.0, width)
        } else {
            width
        };
        let apart = beside(a.log_det, steep, 0.0, meet).min(beside(far, flat, meet, width));

        let most = ((a.bent * b.bent).sqrt() * (0.5 * width).exp()).max(a.bent).max(b.bent);
        let bend = ((b.bent - a.bent) / width - 0.5 * width * most).max(-most);
        let bend = bend / if bend < 0.0 { a.scale } else { b.scale };
        // `φ` grows with the misfit at most in proportion, and `P′` is never above that.
        let share = most / a.misfit.max(most).max(f64::MIN_POSITIVE);
        let spread = (steep - flat - 2.0 * (a.rounding + b.rounding)).max(0.0) / growth;
        let curvature = 0.5 * (bend - most / a.scale * share + spread);
        let follow = |value: f64, slope: f64| {
            let turn = if curvature > 0.0 { (-slope / curvature).clamp(0.0, width) } else { width };
            value.min(value + turn * (slope + 0.5 * curvature * turn))
        };
        let forward = follow(a.value, 0.5 * (a.bent / a.scale - steep));
        let back = follow(b.value, 0.5 * (flat - b.bent / b.scale));
        apart.max(forward).max(back)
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

/// The only smooth of a model, in the coefficients of its builder.
#[derive(Clone)]
pub struct LoneSmooth {
    pub smooth: LocalSmoothTermBuild,
    /// Whether the model has a constant beside it.
    pub level: bool,
}

impl LoneSmooth {
    /// The first smooth of `model`, which has no other terms.
    pub fn build(
        data: ArrayView2<'_, f64>,
        model: &TermCollectionSpec,
    ) -> Result<Self, BasisError> {
        let terms = std::slice::from_ref(&model.smooth_terms);
        let planned = plan_joint_spatial_centers_for_term_blocks(data, terms)?;
        let mut workspace = BasisWorkspace::new();
        Ok(Self {
            smooth: build_single_local_smooth_term(data, &planned[0][0], &mut workspace)?,
            level: term_collection_has_global_intercept(model),
        })
    }
}

/// The score of the only smooth of `model` at the rows of `values` ([`smooth_score`]). `None` also
/// for a size that the smooth can't have.
pub fn score_alone(
    values: ArrayView2<'_, f64>,
    model: &TermCollectionSpec,
    data: &WorkingData<'_>,
) -> Result<Option<SmoothScore>, BasisError> {
    if term_collection_has_global_intercept(model) {
        let terms = std::slice::from_ref(&model.smooth_terms);
        let Ok(planned) = plan_joint_spatial_centers_for_term_blocks(values, terms) else {
            return Ok(None);
        };
        if let Ok(Some(kernel)) = KernelSmooth::of(values, &planned[0][0]) {
            let response = Response::new(data);
            let Some(matrices) = Matrices::of_kernel(&kernel, &response)? else {
                return Ok(None);
            };
            return matrices.score(&response, data, 1.0);
        }
    }
    let Ok(alone) = LoneSmooth::build(values, model) else {
        return Ok(None);
    };
    smooth_score(&alone, data)
}

/// The score of a smooth, and the constant beside it, for `data`. The ridge on the smooth's
/// unpenalized functions is left out, as it is for a B-spline.
///
/// `None` for a smooth with several penalties on its shape, whose strengths one search does not
/// find, and where the rows and the penalty leave a direction open. A ridge on more than the
/// unpenalized functions is a penalty on the shape too: that of a harmonic sphere holds every
/// coefficient.
pub fn smooth_score(
    alone: &LoneSmooth,
    data: &WorkingData<'_>,
) -> Result<Option<SmoothScore>, BasisError> {
    let response = Response::new(data);
    let Some((matrices, normalization)) = Matrices::of_columns(alone, &response)? else {
        return Ok(None);
    };
    matrices.score(&response, data, normalization)
}

/// The response under its weights.
struct Response {
    weights: Array1<f64>,
    total: f64,
    /// The response from its mean.
    centered: Array1<f64>,
    /// That times its weight.
    weighted: Array1<f64>,
}

impl Response {
    fn new(data: &WorkingData<'_>) -> Self {
        let weights = data.weights.to_owned();
        let total = weights.sum();
        let mean = weights.dot(&data.response) / total;
        let centered = data.response.mapv(|y| y - mean);
        let weighted = &weights * &centered;
        Self { weights, total, centered, weighted }
    }
}

/// What a score reads of the functions of a smooth and the constant.
struct Matrices {
    /// The Cholesky factor of `see·G + bend·S`. The two numbers give each matrix a mean diagonal
    /// of one, so that neither hides the other.
    lower: Array2<f64>,
    /// `bend·S`.
    bending: Array2<f64>,
    /// The product of each function with the weighted response.
    moments: Array1<f64>,
    /// The number of functions that the penalty leaves free.
    lines: usize,
    see: f64,
    bend: f64,
}

impl Matrices {
    /// `None` where the rows and the penalty leave a direction open.
    fn new(
        gram: &Array2<f64>,
        penalty: &Array2<f64>,
        moments: Array1<f64>,
        lines: usize,
    ) -> Option<Self> {
        let size = gram.nrows() as f64;
        let [see, bend] = [gram, penalty].map(|matrix| size / matrix.diag().sum());
        let bending = penalty * bend;
        let factor = (gram * see + &bending).cholesky(Side::Lower).ok()?;
        Some(Self { lower: factor.lower_triangular(), bending, moments, lines, see, bend })
    }

    /// The free polynomials of a kernel have the constant.
    fn of_kernel(kernel: &KernelSmooth, response: &Response) -> Result<Option<Self>, BasisError> {
        let (gram, moments) = kernel.sums(response.weights.view(), response.weighted.view())?;
        let (size, lines) = kernel.size();
        let mut penalty = Array2::eye(size);
        penalty.slice_mut(s![..lines, ..lines]).fill(0.0);
        Ok(Self::new(&gram, &penalty, moments, lines))
    }

    /// With the normalization of the penalty.
    fn of_columns(
        LoneSmooth { smooth, level }: &LoneSmooth,
        response: &Response,
    ) -> Result<Option<(Self, f64)>, BasisError> {
        let ridge = |penalty: &&ActivePenalty| {
            matches!(penalty.info.source, PenaltySource::DoublePenaltyNullspace)
        };
        let (ridges, shape): (Vec<_>, Vec<_>) = smooth.active_penalties.iter().partition(ridge);
        let [penalty] = shape[..] else {
            return Ok(None);
        };
        let design = &smooth.design;
        let lines = design.ncols() - penalty.info.effective_rank;
        if ridges.iter().any(|ridge| ridge.info.effective_rank > lines) {
            return Ok(None);
        }
        let gram = design.diag_xtw_x(&response.weights).map_err(BasisError::InvalidInput)?;
        let moments = design.apply_transpose(&response.weighted);
        let matrices = Self::new(&gram, &penalty.matrix, moments, lines).map(|matrices| {
            let matrices = if *level { matrices.beside_level(design, response) } else { matrices };
            (matrices, penalty.info.normalization_scale)
        });
        Ok(matrices)
    }

    /// With the constant as one more function, unless it is one of the smooth's own lines.
    fn beside_level(self, design: &DesignMatrix, response: &Response) -> Self {
        let Self { mut lower, mut bending, mut moments, mut lines, see, bend } = self;
        // The smooth's best copy of the constant. If it misses nothing, the smooth has the
        // constant. The bound is the one that a model decides this by.
        let Response { weights, total, weighted, .. } = response;
        let row = design.apply_transpose(weights) * see;
        let row = forward_substitution_lower_vector(&lower, &row);
        let copy = back_substitution_lower_transpose(&lower, &row);
        let missed = weights.dot(&design.apply(&copy).mapv(|value| (1.0 - value).powi(2)));
        if missed > f64::EPSILON * total {
            let left = see * missed + copy.dot(&bending.dot(&copy));
            let size = lower.nrows();
            lower = with_last_row(&lower, &row, left.sqrt());
            bending = with_last_row(&bending, &Array1::zeros(size), 0.0);
            moments = moments.iter().copied().chain([weighted.sum()]).collect();
            lines += 1;
        }
        Self { lower, bending, moments, lines, see, bend }
    }

    /// The best evidence of the smooth, whose penalty was divided by `normalization`.
    fn score(
        &self,
        response: &Response,
        data: &WorkingData<'_>,
        normalization: f64,
    ) -> Result<Option<SmoothScore>, BasisError> {
        let Some(model) = SpectralModel::new(self, response, data)? else {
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
    noise: Noise,
    range: (f64, f64),
    /// The rounding of every `g` and of every `s`.
    errors: [f64; 2],
}

impl SpectralModel {
    fn new(
        matrices: &Matrices,
        response: &Response,
        data: &WorkingData<'_>,
    ) -> Result<Option<Self>, BasisError> {
        let &Matrices { ref lower, ref bending, ref moments, lines, see, bend } = matrices;
        let half = forward_substitution_lower_matrix(lower, bending);
        let whole = forward_substitution_lower_matrix(lower, half.t());
        let (shares, axes) = whole
            .eigh(Side::Lower)
            .map_err(|error| BasisError::InvalidInput(error.to_string()))?;
        let moments = axes.t().dot(&forward_substitution_lower_vector(lower, moments));
        let error = lower.nrows() as f64 * f64::EPSILON;
        let free = moments.iter().take(lines).map(|moment| see * moment * moment);
        let spread = response.weighted.dot(&response.centered) - free.sum::<f64>();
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
        let observations = data.rows();
        Ok(Some(Self {
            penalized,
            lines,
            spread,
            observations,
            noise: Noise { bounds: data.scale, freedom: observations - lines as f64 },
            range: (least + log_gradient_resolution(), most - log_gradient_resolution()),
            errors: [error / see, error / bend],
        }))
    }
}

/// `matrix` with one more row, `row` and then `corner`, and one more column of zeros above it.
fn with_last_row(matrix: &Array2<f64>, row: &Array1<f64>, corner: f64) -> Array2<f64> {
    let size = matrix.nrows();
    let mut grown = Array2::zeros((size + 1, size + 1));
    grown.slice_mut(s![..size, ..size]).assign(matrix);
    grown.slice_mut(s![size, ..size]).assign(row);
    grown[[size, size]] = corner;
    grown
}

impl SpectralModel {
    fn evidence(&self, rho: f64) -> Option<Evidence> {
        let strength = rho.exp();
        let (mut misfit, mut log_det) = (self.spread, 0.0);
        let (mut penalized, mut slope) = (0.0, 0.0);
        for &Direction { seen, bent, moment } in &self.penalized {
            let (held, whole) = (strength * bent, seen + strength * bent);
            misfit -= moment / whole;
            log_det += (seen / held).ln_1p();
            penalized += held / whole;
            slope += held * moment / (whole * whole);
        }
        let scale = self.noise.scale(misfit);
        let value = 0.5 * (self.noise.cost(misfit) + log_det);
        (scale > 0.0 && value.is_finite()).then(|| Evidence {
            rho,
            value,
            log_det,
            penalized,
            rounding: self.rounding(strength),
            free: (self.lines + self.penalized.len()) as f64 - penalized,
            bent: slope,
            scale,
            misfit,
        })
    }

    fn rounding(&self, strength: f64) -> f64 {
        let error = self.errors[0] + strength * self.errors[1];
        self.penalized.iter().map(|at| error / (at.seen + strength * at.bent)).sum()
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

    fn noise(&self) -> Noise {
        self.noise
    }

    fn evidences(&self, rhos: Lanes) -> Option<[Evidence; LANES]> {
        let [a, b, c, d] = rhos.map(|rho| self.evidence(rho));
        Some([a?, b?, c?, d?])
    }
}
