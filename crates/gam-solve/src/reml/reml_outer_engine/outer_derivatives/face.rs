//! A constrained mode whose active rows move with the outer coordinates.
//!
//! On its face the mode keeps `A(θ)β̂ = b(θ)`, and `∇F(β̂) = Aᵀμ` with the multipliers `μ`. Where a
//! `ψ` coordinate moves the rows, the mode follows them off the old face. With `A⁺` the minimum-norm
//! inverse of the active rows, `K` the inverse of `M` on their null space and `r` the right-hand
//! side `Mβ̈ = r` of a free mode,
//!
//! ```text
//!   nᵢ  = A⁺(ḃᵢ − Ȧᵢβ̂)
//!   β̇ᵢ  = nᵢ − K(gᵢ + Mnᵢ − Ȧᵢᵀμ)
//!   μ̇ᵢ  = A⁺ᵀ(Mβ̇ᵢ + gᵢ − Ȧᵢᵀμ)
//!   Nᵢⱼ = A⁺(b̈ᵢⱼ − Äᵢⱼβ̂ − Ȧᵢβ̇ⱼ − Ȧⱼβ̇ᵢ)
//!   β̈ᵢⱼ = Nᵢⱼ + K(rᵢⱼ + Äᵢⱼᵀμ + Ȧᵢᵀμ̇ⱼ + Ȧⱼᵀμ̇ᵢ − MNᵢⱼ)
//! ```
//!
//! The penalized fit at the mode gains `μᵀ(ḃᵢ − Ȧᵢβ̂)` in its first derivatives and
//! `μ̇ⱼᵀ(ḃᵢ − Ȧᵢβ̂) + μᵀ(b̈ᵢⱼ − Äᵢⱼβ̂ − Ȧᵢβ̇ⱼ)` in its second ones.

use super::*;
use crate::constrained_posterior::ConeRowMotion;
use ndarray::Axis;
use std::collections::BTreeMap;

/// The face a constrained mode sits on.
#[derive(Debug)]
pub struct ActiveFace {
    pub(crate) geometry: ActiveConstraintFaceGeometry,
    /// [`ActiveLinearConstraintBlock::sources`].
    pub(crate) sources: Option<Vec<usize>>,
    /// `M`, the inner stationarity Hessian in the operator's units.
    pub(crate) stationarity: Array2<f64>,
}

impl ActiveFace {
    /// The active rows' part of a motion of the whole constraint system.
    fn active(&self, motion: &ConeRowMotion) -> Result<ConeRowMotion, String> {
        let sources = self.sources.as_ref().ok_or_else(|| {
            "the constraint rows move, and the active ones came without their places among them"
                .to_string()
        })?;
        Ok(ConeRowMotion {
            rows: motion.rows.select(Axis(0), sources),
            bounds: motion.bounds.select(Axis(0), sources),
        })
    }

    /// `A⁺rhs`. Dependent active rows that move apart have no common solution: the mode leaves one
    /// of them and has no derivative there.
    pub(crate) fn follow(&self, rhs: &Array1<f64>) -> Result<Array1<f64>, String> {
        let solution = self.geometry.minimum_norm_particular(rhs)?;
        if solution.residual_inf > solution.residual_tolerance {
            return Err(format!(
                "dependent active constraint rows move apart by {:e} (rounding {:e}), so the mode \
                 has no derivative",
                solution.residual_inf, solution.residual_tolerance
            ));
        }
        Ok(solution.delta)
    }
}

/// The active rows' motion along one `ψ` coordinate.
struct FaceRate {
    /// `Ȧ`.
    rows: Array2<f64>,
    /// `ḃ − Ȧβ̂`.
    slack: Array1<f64>,
    /// `n`.
    normal: Array1<f64>,
}

/// What the moving rows add to the second derivatives of one pair.
pub(crate) struct FacePair {
    /// `N`.
    normal: Array1<f64>,
    /// What joins the right-hand side of `β̈` under `K`, in the operator's units.
    pull: Array1<f64>,
    /// What joins the pair's `∂²F|_β − gᵢᵀvⱼ`.
    pub(crate) cost_rate: f64,
}

/// The moving rows of one constrained mode.
pub(crate) struct FaceMotion<'a> {
    solution: &'a InnerSolution<'a>,
    face: &'a ActiveFace,
    source: &'a dyn ConeRowMotionSource,
    /// `μ`.
    multipliers: Array1<f64>,
    /// By `ψ` coordinate; `None` where it leaves the rows in place.
    rates: Vec<Option<FaceRate>>,
}

impl<'a> FaceMotion<'a> {
    /// `None` where no coordinate moves the rows of this mode's face.
    pub(crate) fn new(solution: &'a InnerSolution<'a>) -> Result<Option<Self>, String> {
        let Some(term) = solution.cone_normalizer.as_deref() else { return Ok(None) };
        let (Some(face), Some(source)) =
            (term.face.as_deref(), term.input.constraint_motion.as_deref())
        else {
            return Ok(None);
        };
        let rates = (0..solution.ext_coords.len())
            .map(|ext| {
                let Some(motion) = source.first(ext)? else { return Ok(None) };
                let ConeRowMotion { rows, bounds } = face.active(&motion)?;
                let slack = bounds - rows.dot(&solution.beta);
                let normal = face.follow(&slack)?;
                Ok(Some(FaceRate { rows, slack, normal }))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let multipliers = face.geometry.multipliers(&term.input.gradient);
        let moves = rates.iter().any(Option::is_some);
        Ok(moves.then_some(Self { solution, face, source, multipliers, rates }))
    }

    /// `μᵀ(ḃ − Ȧβ̂)`.
    pub(crate) fn cost_rate(&self, ext: usize) -> f64 {
        self.rates[ext].as_ref().map_or(0.0, |rate| self.multipliers.dot(&rate.slack))
    }

    /// `n`.
    pub(crate) fn normal(&self, ext: usize) -> Option<&Array1<f64>> {
        self.rates[ext].as_ref().map(|rate| &rate.normal)
    }

    /// Turn the score `g` into `g + Mn − Ȧᵀμ`, whose image under `K` is the motion along the face.
    pub(crate) fn shift_score(&self, ext: usize, score: &mut Array1<f64>) {
        if let Some(rate) = &self.rates[ext] {
            *score += &self.face.stationarity.dot(&rate.normal);
            let turned = rate.rows.t().dot(&self.multipliers);
            score.scaled_add(-self.solution.rho_curvature_scale, &turned);
        }
    }

    /// Every pair one of whose coordinates moves the rows.
    pub(crate) fn pairs(
        &self,
        first: &OuterFirstOrder<'_>,
    ) -> Result<BTreeMap<(usize, usize), FacePair>, String> {
        let units = self.solution.rho_curvature_scale;
        let modes = &first.mode_responses;
        let rho_count = first.lambdas.len();
        let ext = |idx: usize| idx.checked_sub(rho_count);
        let rate = |idx: usize| ext(idx).and_then(|ext| self.rates[ext].as_ref());
        let multiplier_rates: Vec<Array1<f64>> = (0..modes.len())
            .map(|idx| {
                let along = first.operator_score(idx) - self.face.stationarity.dot(&modes[idx]);
                let mut along = along / units;
                if let Some(rate) = rate(idx) {
                    along -= &rate.rows.t().dot(&self.multipliers);
                }
                self.face.geometry.multipliers(&along)
            })
            .collect();
        let mut pairs = BTreeMap::new();
        for i in 0..modes.len() {
            for j in i..modes.len() {
                let (left, right) = (rate(i), rate(j));
                if left.is_none() && right.is_none() {
                    continue;
                }
                let second = match (ext(i), ext(j)) {
                    (Some(i), Some(j)) => self.source.second(i, j)?,
                    _ => None,
                };
                let mut slack = Array1::<f64>::zeros(self.multipliers.len());
                let mut pull = Array1::<f64>::zeros(self.solution.beta.len());
                if let Some(second) = second {
                    let second = self.face.active(&second)?;
                    slack += &(second.bounds - second.rows.dot(&self.solution.beta));
                    pull += &second.rows.t().dot(&self.multipliers);
                }
                let mut cost_rate = 0.0;
                if let Some(rate) = left {
                    slack += &rate.rows.dot(&modes[j]);
                    pull += &rate.rows.t().dot(&multiplier_rates[j]);
                    cost_rate += rate.slack.dot(&multiplier_rates[j]);
                }
                cost_rate += self.multipliers.dot(&slack);
                if let Some(rate) = right {
                    slack += &rate.rows.dot(&modes[i]);
                    pull += &rate.rows.t().dot(&multiplier_rates[i]);
                }
                let normal = self.face.follow(&slack)?;
                pull *= units;
                pull -= &self.face.stationarity.dot(&normal);
                pairs.insert((i, j), FacePair { normal, pull, cost_rate });
            }
        }
        Ok(pairs)
    }
}

impl OuterFirstOrder<'_> {
    /// What the moving rows add to the pair `i ≤ j`, `None` where neither coordinate moves them.
    pub(crate) fn face_pair(&self, i: usize, j: usize) -> Result<Option<&FacePair>, String> {
        let Some(face) = &self.face else { return Ok(None) };
        let pairs = self.face_pairs.get_or_init(|| face.pairs(self));
        Ok(pairs.as_ref().map_err(String::clone)?.get(&(i, j)))
    }

    /// `β̈` of every pair from the right-hand side `Mβ̈ = r` of a free mode.
    pub(crate) fn second_responses(
        &self,
        indices: &[(usize, usize)],
        right_hand_sides: &[Array1<f64>],
    ) -> Result<Vec<Array1<f64>>, String> {
        let mode_kernel = self.solution.mode_response_operator();
        let mut stacked = Array2::<f64>::zeros((mode_kernel.dim(), indices.len()));
        for (index, &(i, j)) in indices.iter().enumerate() {
            let mut column = stacked.column_mut(index);
            column.assign(&right_hand_sides[index]);
            if let Some(pair) = self.face_pair(i, j)? {
                column += &pair.pull;
            }
        }
        let responses = mode_kernel.solve_multi(&stacked);
        indices
            .iter()
            .zip(responses.columns())
            .map(|(&(i, j), response)| {
                let mut response = response.to_owned();
                if let Some(pair) = self.face_pair(i, j)? {
                    response += &pair.normal;
                }
                Ok(response)
            })
            .collect()
    }
}
