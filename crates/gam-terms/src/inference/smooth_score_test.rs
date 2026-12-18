//! Variance-component test of one term, from its score.
//!
//! A penalized smooth `f_j(x) = X_j·β_j` is the random effect
//! `β_j ~ N(0, φτ·K)` with `K` the fixed covariance direction below, and "no
//! effect" is the boundary null `τ = 0`. So are the levels of a factor and a
//! linear slope under its ridge, with `K = I`: one column is then the partial `t`
//! test of the unpenalized slope, and a balanced factor its analysis-of-variance
//! `F` test. The data enter through the term's score vector
//!
//! ```text
//! s = X_jᵀ W (z − X_o β̃_o),
//! ```
//!
//! where `o` is every other coefficient and `z` the working response.
//!
//! `β̃_o` is the UNPENALIZED fit of `z` on the other columns, so `s` is blind to
//! them: whatever the other terms' true curves are, they move `s` by nothing.
//! Their fitted smoothing parameters must not enter. A penalized `β̃_o` leaves
//! the shrinkage bias of the other curves in `s`, and that bias correlates with
//! `X_j` as soon as the covariates do. Worse, the full fit chooses `λ_o` with the
//! tested term present, so in some samples the null term absorbs a real
//! neighbour, `λ_o` runs to its rail, and the score then rejects with certainty
//! (at latent correlation 0.9 the size at the 5% level was about 15%).
//!
//! Projecting out a direction costs a degree of freedom, and a basis can have nearly as many as
//! there are rows: 27 columns for one curve left 11 of 40, and a slope of three standard errors
//! passed for noise. So the roughest bends of another smooth keep the prior of the fit
//! ([`KeptPrior`]), and a larger basis costs the test nothing. Rough is told by the smooth's
//! penalties on shape and not by the ridge on what they leave free; several of them count at their
//! fitted strengths. Projected out are, from the smoothest on, the functions they leave free, at
//! least as many bends as [`crate::smooth::starting_bends`] says, and every bend up to the last
//! that the data determine more than the prior does. What is left of a real curve in the others is
//! below their noise.
//!
//! The other exception is a genuine random effect (`group(g)`). Its levels are
//! draws from the fitted prior, not fixed unknowns, so `β̃_o` keeps that prior
//! `P` on them and `C` below carries their variance. Projecting them out would
//! leave no score for any covariate that is constant within a group. The curves of `fs(x, g)` are
//! such draws too, or `s(x)` beside them would have no score.
//!
//! Their average over the levels is not a draw around zero: the levels can share a curve that the
//! model has no term for, and a covariate that follows `x` would take it over. So the test of a
//! term that has no covariate of theirs projects the average out
//! ([`crate::smooth::CurveAverage`]), and only what the levels differ by keeps the prior. A term
//! of `x` describes that average, which stays in its test. The strengths and the scale of such a
//! test are those of its own model, not of the fit, whose prior also covers the average.
//!
//! The fit estimates that prior, and `φ`, from the data. Of the ten group means behind a
//! covariate that is constant within ten groups, a slope leaves eight degrees of freedom for the
//! variance between groups, however many rows a group has. Taking that variance as known would
//! reject too many true nulls. So the reference law has the degrees of freedom of the
//! variance `v = φ/tr(K C)` that the fit judges the score by (Satterthwaite), with `ρ_k` the log
//! strengths of the random effects' priors and `P_k` their shares of `P`:
//!
//! ```text
//! 2/df = Var(log v̂) = 2/ν + 2 gᵀ Cov(ρ̂, log φ̂) + gᵀ Var(ρ̂) g,
//! g_k = −tr(K Aᵀ P_k A) / tr(K C),
//! ```
//!
//! and `2/ν` is absent for a known `φ`. Beside a free average `D′` below holds the charges of these
//! priors too, as shares `b_k`. `log φ̂` then moves with `ρ̂` by `b`, and the variance is
//! `2/ν + (g + b)ᵀ Var(ρ̂) (g + b)`. `v` grows as `C` falls because the score is the
//! generalized least-squares one: `s` carries `C` twice, its variance once. A term that lies
//! within groups has `g = 0` and keeps `ν`. In a balanced design a slope between groups gets the
//! `t` test of the group means. A strength at its limit is a variance fitted at zero. Its `g`
//! is zero as well, and nothing is corrected.
//!
//! With `G = XᵀWX`, `b = XᵀWz` and `A = (G_oo + P)⁻ G_oj`,
//!
//! ```text
//! s = b_j − Aᵀ b_o,        C = Var(s)/φ = G_jj − G_jo A,
//! ```
//!
//! and in the eigenbasis of `K^½ C K^½ = V·diag(κ)·Vᵀ` the whitened score
//! `u = κ^(−½) Vᵀ K^½ s` is `N(0, φI)` under the null, exactly for a Gaussian
//! response, and `N(0, φ(I + τ·diag(κ)))` under the alternative. The p-value is
//! the integrated likelihood-ratio test of those two laws
//! (`variance_component_lr`).
//!
//! When `φ` is estimated, it is judged by the residual of the full model fit
//! unpenalized, `D′ = min_β ‖z − Xβ‖²_W` on `ν = n⁺ − rank(G)`. Bends that keep their prior `P` add
//! `βᵀPβ` to it and their number to `ν`: they are noise of a known covariance. That residual is
//! `W`-orthogonal to `span(X)`, which holds the score, so `s` and `D′` are
//! independent and `D′/φ ~ χ²_ν`. The penalized fit's residual has neither
//! property and makes the test anti-conservative (gam#3832).
//!
//! `D′` and `b` need no rows. The unpenalized fit is one Newton step from the
//! fitted `β̂` in the same `W`: with `d = XᵀW(z − Xβ̂)` it is `β̂ + G⁻d`, and
//! `D′ = ‖z − Xβ̂‖²_W − dᵀG⁻d`. A standard fit records `b`, `d`, `‖z − Xβ̂‖²_W` and
//! `n⁺` ([`WorkingModel`]), which hold wherever `β̂` is; only at an unconstrained
//! penalized optimum is `b = Hβ̂`.
//!
//! Beyond the Gaussian the row norm is the Pearson term `u_i²/W_F,i` in the
//! expected (Fisher) weight, whose null mean is `φ` per row whatever the link,
//! and not `u_i²/W_H,i` in the observed curvature of `G`: for a Gamma log link
//! `W_H = y/μ`, so `E[(y/μ − 1)²·μ/y] = φ/(1 − φ)` overstates `φ̂`.
//!
//! A Gaussian location-scale fit has two predictors, and its observed curvature couples them: in a
//! row with residual `r` the block of the mean and log σ has determinant `−2r²w²/σ⁴`, so `G` is no
//! covariance once the penalties are off, and near that point its smallest directions make any score
//! look large. The expected information has no such entry ([`ExpectedInformation`]): neither predictor
//! is projected out of the other's score. The mean is a weighted regression `y ~ N(Xβ, φσ̂²/w)` of its
//! own, with `φ` estimated because `σ̂` is fitted to the residuals of `s`. In log σ the level is known.
//!
//! An expectile fit has a loss and no likelihood: its weights are the loss's
//! asymmetry, not inverse variances, so `Var(s)` is not `φC`. There the row
//! scores' own second moment `V = Xᵀdiag(u²)X/φ` replaces `G` in `C`, and only
//! there: `C = V_jj − V_jo A − Aᵀ V_oj + Aᵀ(V_oo + P)A`, which is the `C` above at
//! `V = G`.
//!
//! Why not a Wald test on `β̂_j`: under the null the term's own `λ_j` goes to its
//! boundary in a large share of samples, which puts an atom at `p ≈ 1` in the
//! Wald statistic's law and no fixed reference fits. This test looks at no
//! smoothing parameter of a smooth, so its law holds across the whole unit
//! interval.
//!
//! For a smooth, `K` is the covariance direction of the linear variance-component model
//! `β_j = Σ_l β_l`, one independent component `β_l ~ N(0, φ·τ_l·K_l)` per
//! structural penalty `S_l` of the term. The score for component `l` is
//! `U_l = sᵀ K_l s / φ`, with null mean `t_l = tr(K_l C)`, and the test
//! combines the components with equal weight once each is put on its own null
//! scale:
//!
//! ```text
//! K = Σ_l K_l / t_l.
//! ```
//!
//! `K_l` is penalty `l`'s share of the prior covariance. With the penalties at
//! the base precision `P = Σ_l a_l S_l`, `a_l = 1/tr(G_jj⁺ S_l)`, the prior
//! covariance is `P⁻¹` and
//!
//! ```text
//! K_l = P⁻¹ (a_l S_l) P⁻¹ = −∂(Σ_k λ_k S_k)⁻¹/∂ log λ_l  at λ = a,
//! ```
//!
//! so `Σ_l K_l = P⁻¹`. Every ingredient moves with a change of coefficient
//! chart `β = T·γ` (`S_l → TᵀS_lT`, `G_jj → TᵀG_jjT`, `a_l` fixed, `P → TᵀPT`,
//! `K_l → T⁻¹K_lT⁻ᵀ`, `s → Tᵀs`), so `sᵀK_ls` and `t_l` — and the test — do
//! not depend on the chart. The base `a_l` puts every penalty on the scale of
//! the data it penalizes. When the directions each penalty alone charges,
//! `N_l = null(Σ_{k≠l} S_k)`, together make up the block (a smooth with its
//! null-space penalty, whatever functional that penalty charges), `P` is block
//! diagonal on them and `K_l = N_l(N_lᵀS_lN_l)⁻¹N_lᵀ / a_l`: the exact
//! covariance of the component penalty `l` alone governs, whatever the base.
//! The base only matters for genuinely overlapping penalties (a tensor product
//! whose marginal penalties share directions), where no exact split exists and
//! the derivative above is the local split at a data-scaled prior. The
//! Euclidean pseudo-inverse `S_l⁺` is none of this once the ranges are not
//! orthogonal: for a ridge that charges a functional of the curve (the
//! B-spline ridge charges the mean slope through the end values) it points
//! along the functional's row, a curve concentrated at the ends, and leaves a
//! linear effect nearly invisible; and it moves with the chart.
//!
//! That choice does not depend on the scale any penalty was built at
//! (rescaling `S_l` by `c` divides `a_l` by `c` and leaves `a_l S_l`, and so
//! `K_l`, unchanged), and it gives
//! the null space the same standing as the wiggly part: an alternative that is
//! linear in `x` enters through the null-space component with the same weight
//! as a curve enters through the wiggly one. Taking the whole prior
//! covariance `P⁻¹` as `K` does not: it weights directions by the reciprocal of the
//! summed curvature, so the few smoothest wiggly directions dominate `K` and a
//! null-space effect is nearly invisible to the test. Any fixed `K` gives an
//! exact null law, so the choice decides power, never size.
//!
//! "No effect" is the null of the whole term, also of the directions `N` that no
//! penalty shrinks, such as the straight line of a smooth without its null-space
//! penalty. They get a component of their own from the penalty
//!
//! ```text
//! S_0 = G_jj N (NᵀG_jj N)⁻¹ NᵀG_jj,
//! ```
//!
//! which moves with the chart as the others do. It alone charges `N`, so
//! `K_0 = N(NᵀG_jj N)⁻¹Nᵀ` up to scale: `N` on the scale of the data. A term with no
//! penalty at all is this one component.
//!
//! A component whose null mean `t_l` is lost in rounding against `tr(K_l G_jj)`
//! lies inside the span of the other terms; it carries no score and is left out
//! of `K`.

use faer::Side;
use gam_linalg::faer_ndarray::{FaerEigh, FaerSvd, strict_symmetric_eigh};
use gam_linalg::matrix::DesignMatrix;
use ndarray::{Array1, Array2, ArrayView1};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::ops::Range;

use crate::inference::variance_component_lr::{Dispersion, variance_component_p_value};

/// The test of one term. `ref_df` is the null mean of `statistic`.
#[derive(Debug, Clone)]
pub struct SmoothTestResult {
    pub statistic: f64,
    pub ref_df: f64,
    pub p_value: f64,
    /// For a one-column term, the root of `statistic` with the score's sign: the
    /// partial `z` or `t` of the unpenalized slope.
    pub signed_root: Option<f64>,
}

/// Inputs to [`smooth_score_test`], all in one coefficient layout; the term is
/// `coeff_range`. `penalized_hessian` is `H = G + S(λ)` and `weighted_gram` is
/// `G = XᵀWX`. `random_effects` are the coefficient ranges of genuine random
/// effects, which keep the prior `H − G` the fit gave them; every other
/// coefficient is projected out.
#[derive(Debug, Clone)]
pub struct SmoothScoreTestInput<'a> {
    /// `b = XᵀWz`: [`WorkingModel::moment`], or `Hβ̂` at an unconstrained penalized
    /// optimum.
    pub working_moment: ArrayView1<'a, f64>,
    pub penalized_hessian: &'a Array2<f64>,
    pub weighted_gram: &'a Array2<f64>,
    /// `V = Var(Xᵀu)/φ`: `G` itself under a likelihood, or
    /// [`WorkingModel::score_gram`].
    pub score_gram: &'a Array2<f64>,
    pub coeff_range: Range<usize>,
    pub prior: EffectPrior<'a>,
    pub random_effects: &'a [Range<usize>],
    /// What the other smooths keep of theirs.
    pub kept_prior: Option<&'a KeptPrior>,
    /// How precisely the fit knows those priors; `None` takes them as known.
    pub prior_uncertainty: Option<&'a PriorUncertainty>,
    pub scale: ScoreTestScale,
}

/// Another smooth of the model, whose roughest bends keep their prior; see the module docs.
#[derive(Debug, Clone)]
pub struct NeighbourSmooth {
    pub columns: Range<usize>,
    /// The sum of its penalties on shape, at any scale.
    pub shape: Array2<f64>,
    /// How many of the bends are projected out in any case.
    pub projected: usize,
}

impl NeighbourSmooth {
    /// A root `R` of the precision `RᵀR` that the bends keep, with a row for each, from the blocks of
    /// `H` and `G` on the columns.
    fn kept(&self, h: &Array2<f64>, g: &Array2<f64>) -> Result<Array2<f64>, SmoothScoreTestRefusal> {
        let spectrum = |matrix: &Array2<f64>| {
            symmetrized(matrix)
                .eigh(Side::Lower)
                .map_err(|_| SmoothScoreTestRefusal::InconsistentFit)
        };
        let (values, vectors) = spectrum(h)?;
        let tolerance = crate::basis::spectral_tolerance(&values);
        let known: Vec<usize> = (0..values.len()).filter(|&i| values[i] > tolerance).collect();
        if known.len() <= self.projected {
            return Ok(Array2::zeros((0, h.nrows())));
        }
        // The directions with `VᵀHV = I`, from the smoothest to the roughest. `VᵀGV` is then what the
        // data hold of each, and the prior holds the rest.
        let units = values.select(ndarray::Axis(0), &known).mapv(f64::sqrt);
        let directions = vectors.select(ndarray::Axis(1), &known) / &units;
        let (bends, turn) = spectrum(&directions.t().dot(&self.shape.dot(&directions)))?;
        let directions = directions.dot(&turn);
        let prior = Array2::<f64>::eye(known.len()) - directions.t().dot(&g.dot(&directions));
        let free = crate::basis::spectral_tolerance(&bends);
        let free = bends.iter().filter(|&&bend| bend <= free).count();
        let determined = (0..known.len()).rev().find(|&i| prior[[i, i]] < 0.5).map_or(0, |i| i + 1);
        let first = determined.max(free + self.projected);
        if first >= known.len() {
            return Ok(Array2::zeros((0, h.nrows())));
        }
        let (strengths, turn) = spectrum(&prior.slice(ndarray::s![first.., first..]).to_owned())?;
        let root = turn * &strengths.mapv(|strength| strength.max(0.0).sqrt());
        Ok(root.t().dot(&directions.slice(ndarray::s![.., first..]).t()).dot(h))
    }
}

/// The prior that the smooths beside a tested term keep; see the module docs.
#[derive(Debug, Clone)]
pub struct KeptPrior {
    /// Its precision, over all coefficients of the fit.
    pub precision: Array2<f64>,
    /// The number of bends that have it.
    pub bends: usize,
}

impl KeptPrior {
    /// `None` where all of them are projected out whole.
    pub fn beside(
        term: &Range<usize>,
        neighbours: &[NeighbourSmooth],
        penalized_hessian: &Array2<f64>,
        weighted_gram: &Array2<f64>,
    ) -> Result<Option<Self>, SmoothScoreTestRefusal> {
        let size = weighted_gram.nrows();
        let mut kept = Self { precision: Array2::zeros((size, size)), bends: 0 };
        for smooth in neighbours {
            let Range { start, end } = smooth.columns;
            if start < term.end && term.start < end {
                continue;
            }
            if start > end
                || end > size
                || weighted_gram.ncols() != size
                || penalized_hessian.dim() != (size, size)
                || smooth.shape.dim() != (end - start, end - start)
            {
                return Err(SmoothScoreTestRefusal::InconsistentFit);
            }
            let block = ndarray::s![start..end, start..end];
            let root = smooth.kept(
                &penalized_hessian.slice(block).to_owned(),
                &weighted_gram.slice(block).to_owned(),
            )?;
            kept.precision.slice_mut(block).assign(&root.t().dot(&root));
            kept.bends += root.nrows();
        }
        Ok((kept.bends > 0).then_some(kept))
    }

    /// This prior and that of `other` coefficients.
    pub fn with(self, other: &Self) -> Self {
        Self { precision: self.precision + &other.precision, bends: self.bends + other.bends }
    }
}

/// How precisely a fit knows the priors of its random effects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorUncertainty {
    pub strengths: Vec<PriorStrength>,
    /// The covariance of the strengths' logarithms.
    pub covariance: Array2<f64>,
    /// Their covariance with `log φ̂`; zero for a known `φ`.
    pub with_scale: Array1<f64>,
}

/// One estimated strength: the coefficients whose prior it scales, and its share `P_k = λ_k S_k` of
/// their precision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorStrength {
    pub columns: Vec<usize>,
    pub precision: PriorPrecision,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PriorPrecision {
    Ridge(f64),
    Dense(Array2<f64>),
}

impl PriorUncertainty {
    /// Makes room for a coefficient at `index` that no row of the fit has: its row of `A` is zero.
    pub fn insert_coefficient(&mut self, index: usize) {
        for column in self.strengths.iter_mut().flat_map(|strength| &mut strength.columns) {
            *column += usize::from(*column >= index);
        }
    }

    /// `Var(log v̂)/2 − 1/ν` for the kernel root `K^½`, `A` on the coefficients outside `term` and
    /// `judged = tr(K C)`; see the module docs. A strength of the tested term itself is part of the
    /// question.
    fn added_inverse_df(
        &self,
        term: &Range<usize>,
        a: &Array2<f64>,
        root: &Array2<f64>,
        judged: f64,
    ) -> Option<f64> {
        let count = self.strengths.len();
        if self.covariance.dim() != (count, count) || self.with_scale.len() != count {
            return None;
        }
        let slopes = self
            .strengths
            .iter()
            .map(|strength| {
                if strength.columns.iter().any(|column| term.contains(column)) {
                    return Some(0.0);
                }
                let outside = |&c: &usize| if c < term.start { c } else { c - term.len() };
                let rows: Vec<usize> = strength.columns.iter().map(outside).collect();
                if rows.iter().any(|&row| row >= a.nrows()) {
                    return None;
                }
                let reach = a.select(ndarray::Axis(0), &rows).dot(root);
                let charge = match &strength.precision {
                    PriorPrecision::Ridge(ridge) => ridge * (&reach * &reach).sum(),
                    PriorPrecision::Dense(matrix) if matrix.dim() == (rows.len(), rows.len()) => {
                        (&reach * &matrix.dot(&reach)).sum()
                    }
                    PriorPrecision::Dense(_) => return None,
                };
                Some(-charge / judged)
            })
            .collect::<Option<Array1<f64>>>()?;
        let added = slopes.dot(&self.with_scale) + 0.5 * slopes.dot(&self.covariance.dot(&slopes));
        added.is_finite().then_some(added)
    }
}

/// The covariance direction `K` of the tested coefficients.
#[derive(Debug, Clone, Copy)]
pub enum EffectPrior<'a> {
    /// Independent and identically distributed: the levels of a factor, one slope.
    Independent,
    /// One component per structural penalty `S_l`, each `m × m`, at any scale, and one for the
    /// directions that none of them shrinks.
    Penalties(&'a [Array2<f64>]),
}

/// The dispersion the score is referred to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScoreTestScale {
    /// `φ` is known, and `covariance_scale` is the `φ` that turns `G` into the
    /// score's information (`1` for a family whose working weight carries it).
    Known { covariance_scale: f64 },
    /// `φ` is estimated by `D′/ν`, from [`WorkingModel::unpenalized_residual`].
    Estimated { deviance: f64, df: f64 },
}

/// A fit's working linear model `z ~ N(Xβ, φW⁻¹)`, reduced to what its score
/// tests read, so a saved fit needs no rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkingModel {
    /// `XᵀWz`, with every offset taken out of `z`.
    pub moment: Array1<f64>,
    /// `Xᵀu`, with `u_i` the row's score in `η`.
    pub gradient: Array1<f64>,
    /// `Σ_i u_i²/W_F,i`, each term of null mean `φ` in the units of `G`. See the
    /// module docs for why the weight is the expected one.
    pub weighted_norm: f64,
    /// `n⁺`, the rows with `W_F,i > 0`. Where the family reads prior weights as counts of rows, it is
    /// their sum.
    pub rows: usize,
    /// `Xᵀdiag(u²)X/φ` for a fit whose weights are not inverse variances; `None`
    /// under a likelihood, where it is `G`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_gram: Option<Array2<f64>>,
    /// `None` without a random effect, or where the fit has no covariance of its strengths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_uncertainty: Option<PriorUncertainty>,
    /// Set for a location-scale fit, whose tests read it in place of the fit's own curvature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<ExpectedInformation>,
}

/// The expected information of a location-scale fit, which is zero between its two predictors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpectedInformation {
    /// `G = XᵀW_F X`.
    pub gram: Array2<f64>,
    /// `G` and the penalties.
    pub penalized: Array2<f64>,
    /// The number of coefficients of the mean, which come first. `weighted_norm` and `rows` are
    /// those of the mean alone.
    pub mean: usize,
}

impl WorkingModel {
    /// The working model at the linear predictor `eta` (offsets excluded), with
    /// curvature weights `W_H`, expected weights `W_F` and row scores `u`.
    ///
    /// A row with `W_F,i = 0` and `u_i = 0` is an absent row. A negative `W_F,i`, or
    /// a score on a row with none, leaves `z` undefined, and there is no model.
    pub fn new(
        design: &DesignMatrix,
        eta: ArrayView1<'_, f64>,
        curvature_weights: ArrayView1<'_, f64>,
        expected_weights: ArrayView1<'_, f64>,
        scores: ArrayView1<'_, f64>,
    ) -> Option<Self> {
        let n = design.nrows();
        if [eta.len(), curvature_weights.len(), expected_weights.len(), scores.len()] != [n; 4] {
            return None;
        }
        let (mut weighted_norm, mut rows) = (0.0, 0);
        for (&w, &u) in expected_weights.iter().zip(&scores) {
            if !(w.is_finite() && u.is_finite()) || w < 0.0 || (w == 0.0 && u != 0.0) {
                return None;
            }
            if w > 0.0 {
                weighted_norm += u * u / w;
                rows += 1;
            }
        }
        // A residual at the rounding of `Xβ̂` is an exact fit, not a small `φ`.
        let operands = eta.iter().zip(&expected_weights).zip(&scores).map(|((&eta, &w), &u)| {
            eta.abs() + if w > 0.0 { (eta + u / w).abs() } else { 0.0 }
        });
        if gam_problem::weighted_residual_is_at_roundoff_floor(
            weighted_norm,
            expected_weights.iter().copied(),
            operands,
            design.ncols() + 1,
        ) {
            weighted_norm = 0.0;
        }
        let gradient = design.transpose_vector_multiply(&scores.to_owned());
        let moment = design.transpose_vector_multiply(&(&curvature_weights * &eta + &scores));
        gradient
            .iter()
            .chain(&moment)
            .all(|v| v.is_finite())
            .then_some(Self {
                moment,
                gradient,
                weighted_norm,
                rows,
                score_gram: None,
                prior_uncertainty: None,
                expected: None,
            })
    }

    /// The full model's unpenalized residual `D′` and its degrees of freedom
    /// `ν = n⁺ − rank(G)`; see the module docs. `gradient` is [`Self::gradient`] in the
    /// coordinates of `gram`, which for a constrained fit are those of the face its mode lies on.
    pub fn unpenalized_residual(
        &self,
        gradient: &Array1<f64>,
        gram: &Array2<f64>,
    ) -> Result<ScoreTestScale, SmoothScoreTestRefusal> {
        self.residual_beside(gradient, gram, None)
    }

    /// The same residual where the neighbours of the tested term keep a prior, with the coefficients
    /// that `gradient` was taken at. `gram` may be the leading block of the fit's.
    pub fn residual_beside(
        &self,
        gradient: &Array1<f64>,
        gram: &Array2<f64>,
        kept: Option<(&KeptPrior, &Array1<f64>)>,
    ) -> Result<ScoreTestScale, SmoothScoreTestRefusal> {
        let size = gradient.len();
        if gram.nrows() != size
            || kept.is_some_and(|(kept, at)| kept.precision.nrows() < size || at.len() < size)
        {
            return Err(SmoothScoreTestRefusal::InconsistentFit);
        }
        // An exact fit has no noise to estimate, whatever the prior says of its bends.
        if !(self.weighted_norm > 0.0) {
            return Err(SmoothScoreTestRefusal::ResidualDfUnavailable);
        }
        let (mut squares, mut terms) = (self.weighted_norm, self.rows);
        let (mut gradient, mut gram) = (Cow::Borrowed(gradient), Cow::Borrowed(gram));
        if let Some((kept, at)) = kept {
            let precision = kept.precision.slice(ndarray::s![..size, ..size]);
            let at = at.slice(ndarray::s![..size]);
            let pull = precision.dot(&at);
            squares += at.dot(&pull);
            terms += kept.bends;
            *gradient.to_mut() -= &pull;
            *gram.to_mut() += &precision;
        }
        // `rank(G)` is the column rank of `X`, which no column's units change, so
        // it is decided on the Jacobi-equilibrated Gram: judged against the raw
        // `λ_max(G)`, a calendar-year column beside a spline basis sent the basis's
        // real small directions to the null space (gam#4415). `d` lies in
        // `range(G)`, so `dᵀG⁻d` is the same for every generalized inverse.
        let inverse = equilibrated_pseudo_inverse(&gram).ok_or(SmoothScoreTestRefusal::InconsistentFit)?;
        let explained = gradient.dot(&inverse.inverse.dot(&*gradient));
        let df = terms as f64 - inverse.rank as f64;
        let deviance = squares - explained;
        // `‖z − Xβ̂‖²_W` sums `n⁺` terms and `dᵀG⁻d` sums `rank` more; a difference
        // inside their accumulation band is not resolved from zero.
        let band = gam_linalg::roundoff::accumulation_band(
            terms + inverse.rank,
            squares + explained,
        );
        if !(df > 0.0) || !(deviance > band) {
            return Err(SmoothScoreTestRefusal::ResidualDfUnavailable);
        }
        Ok(ScoreTestScale::Estimated { deviance, df })
    }
}

/// Why no score test exists for a term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothScoreTestRefusal {
    /// The inputs are not one finite fit in one layout: a dimension disagrees,
    /// an entry is not finite, or the covariance scale is not positive.
    InconsistentFit,
    /// The term's score has no variance left once the other columns are
    /// projected out: the term is not identified apart from the rest of the model.
    NotIdentified,
    /// The likelihood curvature `G` leaves the term's score an indefinite
    /// covariance, so the score has no variance law to refer it to.
    IndefiniteCurvature,
    /// The scale is estimated but the full model fit unpenalized leaves no
    /// residual: `n⁺ ≤ rank(G)`, or a residual `D′` not resolved from zero.
    ResidualDfUnavailable,
}

/// The variance-component score test of one term; see the module docs.
///
/// The returned `statistic` is `|u|²/φ̂`, the squared length of the whitened
/// score, whose null mean is the reported `ref_df`, its number of coordinates.
/// The p-value also uses where that length lies: the same length counts for more
/// along the directions the penalties leave cheap.
pub fn smooth_score_test(
    input: SmoothScoreTestInput<'_>,
) -> Result<SmoothTestResult, SmoothScoreTestRefusal> {
    let p = input.working_moment.len();
    let range = input.coeff_range.clone();
    let m = range.len();
    let h = input.penalized_hessian;
    let g = input.weighted_gram;
    let v = input.score_gram;
    let penalties: &[Array2<f64>] = match input.prior {
        EffectPrior::Independent => &[],
        EffectPrior::Penalties(penalties) => penalties,
    };
    if m == 0
        || range.end > p
        || h.dim() != (p, p)
        || g.dim() != (p, p)
        || v.dim() != (p, p)
        || input.kept_prior.is_some_and(|kept| kept.precision.dim() != (p, p))
        || penalties.iter().any(|penalty| penalty.dim() != (m, m))
        || matches!(input.scale, ScoreTestScale::Known { covariance_scale }
            if !(covariance_scale.is_finite() && covariance_scale > 0.0))
        || input
            .working_moment
            .iter()
            .chain(h.iter())
            .chain(g.iter())
            .chain(v.iter())
            .chain(penalties.iter().flat_map(|penalty| penalty.iter()))
            .any(|v| !v.is_finite())
    {
        return Err(SmoothScoreTestRefusal::InconsistentFit);
    }

    let other: Vec<usize> = (0..p).filter(|i| !range.contains(i)).collect();
    let term: Vec<usize> = range.clone().collect();
    let b = input.working_moment.to_owned();
    let b_j = select_vector(&b, &term);
    let g_jj = select(g, &term, &term);
    let v_jj = select(v, &term, &term);
    let trace = v_jj.diag().iter().map(|v| v.abs()).sum::<f64>();
    let (score, score_cov, a, summed) = if other.is_empty() {
        (b_j, v_jj, Array2::zeros((0, m)), trace)
    } else {
        let random = |i: usize| input.random_effects.iter().position(|range| range.contains(&i));
        let mut nuisance = Array2::from_shape_fn((other.len(), other.len()), |(r, c)| {
            let (i, k) = (other[r], other[c]);
            if random(i).is_some() && random(i) == random(k) { h[[i, k]] } else { g[[i, k]] }
        });
        if let Some(kept) = input.kept_prior {
            nuisance += &select(&kept.precision, &other, &other);
        }
        let g_oj = select(g, &other, &term);
        let inverse = equilibrated_pseudo_inverse(&nuisance)
            .ok_or(SmoothScoreTestRefusal::InconsistentFit)?;
        if inverse.indefinite {
            return Err(SmoothScoreTestRefusal::IndefiniteCurvature);
        }
        let a = inverse.inverse.dot(&g_oj);
        let score = &b_j - &a.t().dot(&select_vector(&b, &other));
        // `V_oo + P`. With `V = G` the sum below is `G_jj − G_jo A`, written as the
        // congruence it is so that rounding in `A` enters only to second order.
        let spread = nuisance - select(g, &other, &other) + select(v, &other, &other);
        let v_oj = select(v, &other, &term);
        let cross = v_oj.t().dot(&a);
        let cov = &v_jj - &cross - &cross.t() + &a.t().dot(&spread.dot(&a));
        // The trace of the same sum without its signs.
        let reach = a.mapv(f64::abs);
        let summed = trace
            + 2.0 * (&v_oj.mapv(f64::abs) * &reach).sum()
            + (&reach * &spread.mapv(f64::abs).dot(&reach)).sum();
        (score, symmetrized(&cov), a, summed)
    };
    // `C` is a covariance whenever `G` is; a likelihood curvature that is not (an
    // observed information away from a likelihood maximum) gives the score no
    // variance law, and testing on the positive part of `C` would test a
    // different statistic.
    let (score_cov_evals, score_cov_evecs) = score_cov
        .eigh(faer::Side::Lower)
        .map_err(|_| SmoothScoreTestRefusal::InconsistentFit)?;
    let score_cov_tolerance = crate::basis::spectral_noise_tolerance(&score_cov_evals);
    // A direction the other columns span leaves the rounding of the sum behind `C`, not
    // zero. It carries no score: `s` and `C` are both restricted to the resolved ones.
    // Among nearly equal columns `A` is large, and what the sum cancels is far above `V_jj`.
    let resolution = p as f64 * f64::EPSILON * summed;
    if score_cov_evals.iter().any(|&e| e < -score_cov_tolerance.max(resolution)) {
        return Err(SmoothScoreTestRefusal::IndefiniteCurvature);
    }
    let resolved: Vec<usize> = (0..m).filter(|&i| score_cov_evals[i] > resolution).collect();
    if resolved.is_empty() {
        return Err(SmoothScoreTestRefusal::NotIdentified);
    }
    let directions = score_cov_evecs.select(ndarray::Axis(1), &resolved);
    let deviations: Array1<f64> = resolved.iter().map(|&i| score_cov_evals[i].sqrt()).collect();
    // `C^½`, and `(C^½)⁺s`, which is `N(0, φI)` under the null.
    let score_root = &directions * &deviations;
    let white = directions.t().dot(&score) / &deviations;

    // K^½, so that K = K^½·K^½ᵀ.
    let root = match input.prior {
        EffectPrior::Independent => directions,
        EffectPrior::Penalties(penalties) => kernel_root(penalties, &g_jj, &score_root)?,
    };
    let image = score_root.t().dot(&root);
    let (dispersion, scale_inverse_df) = match input.scale {
        ScoreTestScale::Known { covariance_scale } => (covariance_scale, 0.0),
        ScoreTestScale::Estimated { deviance, df } => (deviance / df, 1.0 / df),
    };
    let inverse_df = scale_inverse_df
        + match input.prior_uncertainty {
            Some(prior) => prior
                .added_inverse_df(&range, &a, &root, squared_norm(&image))
                .ok_or(SmoothScoreTestRefusal::InconsistentFit)?,
            None => 0.0,
        };
    // `ν` belongs to the unpenalized residual and the added terms to REML's `φ̂`. Outside a balanced
    // design they agree only roughly, and a sum that is not positive says nothing: `ν` stays.
    let inverse_df = if inverse_df > 0.0 { inverse_df } else { scale_inverse_df };
    let law = if inverse_df > 0.0 {
        Dispersion::Estimated { df: 1.0 / inverse_df }
    } else {
        Dispersion::Known
    };
    // `κ` are the squared singular values of `(C^½)ᵀK^½`, whose left vectors turn `(C^½)⁺s` into `u`.
    let (Some(rotation), singular, _) =
        image.svd(true, false).map_err(|_| SmoothScoreTestRefusal::InconsistentFit)?
    else {
        return Err(SmoothScoreTestRefusal::InconsistentFit);
    };
    let kappa = singular.mapv(|v| v * v);
    let kappa_tolerance = crate::basis::spectral_tolerance(&kappa);
    let (kappa, squares): (Vec<f64>, Vec<f64>) = kappa
        .iter()
        .zip(&rotation.t().dot(&white))
        .filter(|(k, _)| **k > kappa_tolerance)
        .map(|(k, u)| (*k, u * u / dispersion))
        .unzip();
    if kappa.is_empty() {
        return Err(SmoothScoreTestRefusal::NotIdentified);
    }
    let p_value = variance_component_p_value(&kappa, &squares, law);
    if !p_value.is_finite() {
        return Err(SmoothScoreTestRefusal::InconsistentFit);
    }
    let statistic: f64 = squares.iter().sum();
    let signed_root = (m == 1).then(|| statistic.sqrt().copysign(score[0]));
    Ok(SmoothTestResult { statistic, ref_df: kappa.len() as f64, p_value, signed_root })
}

/// `K^½` for `K = Σ_l K_l / tr(K_l C)` over the penalties' components; see the module docs.
fn kernel_root(
    penalties: &[Array2<f64>],
    g_jj: &Array2<f64>,
    score_root: &Array2<f64>,
) -> Result<Array2<f64>, SmoothScoreTestRefusal> {
    let m = g_jj.nrows();
    let data = SpectralRange::of(g_jj)?;
    // `L_l` with `S_l = L_l·L_lᵀ`.
    let mut charges = Vec::with_capacity(penalties.len() + 1);
    let mut coverage = Array2::<f64>::zeros((m, m));
    for penalty in penalties {
        let range = SpectralRange::of(penalty)?;
        coverage += &range.vectors.dot(&range.vectors.t());
        if !range.values.is_empty() {
            charges.push(range.scaled(f64::sqrt));
        }
    }
    let (covered, directions) = coverage
        .eigh(faer::Side::Lower)
        .map_err(|_| SmoothScoreTestRefusal::InconsistentFit)?;
    let coverage_tolerance = crate::basis::spectral_tolerance(&covered);
    let free: Vec<usize> = (0..m).filter(|&i| !(covered[i] > coverage_tolerance)).collect();
    if !free.is_empty() {
        charges.push(charge_on(&directions.select(ndarray::Axis(1), &free), &data)?);
    }
    let data_root = data.scaled(f64::sqrt);
    // The sum runs over the components the other terms leave identified.
    let mut identified = Vec::with_capacity(charges.len());
    for root in component_roots(charges, &data)? {
        let null_mean = squared_norm(&score_root.t().dot(&root));
        let scale = squared_norm(&data_root.t().dot(&root));
        if null_mean > crate::basis::spectral_tolerance_for_dim(m, &Array1::from_elem(1, scale)) {
            identified.push(root / null_mean.sqrt());
        }
    }
    if identified.is_empty() {
        return Err(SmoothScoreTestRefusal::NotIdentified);
    }
    side_by_side(&identified)
}

/// A root of the penalty `S_0 = G N (NᵀGN)⁻¹ NᵀG` on directions `N`; see the module docs. With `G^½`
/// a root of `G`, it is `G^½` on the range of `(G^½)ᵀN`.
fn charge_on(
    directions: &Array2<f64>,
    data: &SpectralRange,
) -> Result<Array2<f64>, SmoothScoreTestRefusal> {
    let data_root = data.scaled(f64::sqrt);
    let (basis, _) = full_rank_svd(&directions.t().dot(&data_root))?;
    Ok(data_root.dot(&basis.t()))
}

/// The eigenvectors of a symmetric matrix whose eigenvalues clear the spectral tolerance, and those
/// eigenvalues.
struct SpectralRange {
    vectors: Array2<f64>,
    values: Array1<f64>,
}

impl SpectralRange {
    fn of(matrix: &Array2<f64>) -> Result<Self, SmoothScoreTestRefusal> {
        let (evals, evecs) = symmetrized(matrix)
            .eigh(faer::Side::Lower)
            .map_err(|_| SmoothScoreTestRefusal::InconsistentFit)?;
        let tolerance = crate::basis::spectral_tolerance(&evals);
        let kept: Vec<usize> = (0..evals.len()).filter(|&i| evals[i] > tolerance).collect();
        Ok(Self {
            vectors: evecs.select(ndarray::Axis(1), &kept),
            values: evals.select(ndarray::Axis(0), &kept),
        })
    }

    /// The eigenvectors, each times `factor` of its eigenvalue.
    fn scaled(&self, factor: impl Fn(f64) -> f64) -> Array2<f64> {
        &self.vectors * &self.values.mapv(factor)
    }
}

/// A root `K_l^½ = P⁻¹(√a_l L_l)` of each variance component's covariance direction
/// `K_l = P⁻¹(a_l S_l)P⁻¹`, at the base precision `P = Σ_l a_l S_l`, `a_l = 1/tr(G_jj⁺ S_l)`, from the
/// roots `L_l` of the penalties; see the module docs.
///
/// With `M` the `√a_l L_l` side by side, `P = MMᵀ` and the roots side by side are `(M⁺)ᵀ`. `P` itself
/// is never formed: it holds the squares of `M`'s singular values, and where one penalty sits on a
/// far larger data scale than another, the other's directions are under the rounding of `P`.
fn component_roots(
    mut charges: Vec<Array2<f64>>,
    data: &SpectralRange,
) -> Result<Vec<Array2<f64>>, SmoothScoreTestRefusal> {
    let data_inverse_root = data.scaled(|value| value.sqrt().recip());
    for charge in &mut charges {
        // A penalty whose range the term's own data never sees has no data
        // scale, and its component no score.
        let data_scale = squared_norm(&data_inverse_root.t().dot(charge));
        if !(data_scale.is_finite() && data_scale > 0.0) {
            return Err(SmoothScoreTestRefusal::NotIdentified);
        }
        *charge /= data_scale.sqrt();
    }
    // `M` has full rank because the charges cover the block.
    let (rows, inverse) = full_rank_svd(&side_by_side(&charges)?)?;
    let roots = inverse.dot(&rows);
    let mut start = 0;
    Ok(charges
        .iter()
        .map(|charge| {
            let columns = start..start + charge.ncols();
            start = columns.end;
            roots.slice(ndarray::s![.., columns]).to_owned()
        })
        .collect())
}

/// `Vᵀ` and `UΣ⁻¹` of `M = UΣVᵀ`, whose rows have to be independent.
fn full_rank_svd(matrix: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), SmoothScoreTestRefusal> {
    let (Some(left), singular, Some(right)) =
        matrix.svd(true, true).map_err(|_| SmoothScoreTestRefusal::InconsistentFit)?
    else {
        return Err(SmoothScoreTestRefusal::InconsistentFit);
    };
    let (rows, columns) = matrix.dim();
    let largest = singular.iter().copied().fold(0.0, f64::max);
    let band = gam_linalg::roundoff::factor_singular_band(rows, columns, largest);
    if singular.iter().filter(|&&value| value > band).count() < rows {
        return Err(SmoothScoreTestRefusal::NotIdentified);
    }
    Ok((right, left / &singular))
}

fn side_by_side(blocks: &[Array2<f64>]) -> Result<Array2<f64>, SmoothScoreTestRefusal> {
    let views: Vec<_> = blocks.iter().map(|block| block.view()).collect();
    ndarray::concatenate(ndarray::Axis(1), &views).map_err(|_| SmoothScoreTestRefusal::InconsistentFit)
}

fn squared_norm(matrix: &Array2<f64>) -> f64 {
    matrix.iter().map(|v| v * v).sum()
}

/// A generalized inverse of a Gram matrix; see [`equilibrated_pseudo_inverse`].
pub struct PseudoInverse {
    pub inverse: Array2<f64>,
    pub rank: usize,
    /// An eigenvalue is negative beyond the rounding of the matrix: it is no Gram.
    pub indefinite: bool,
}

/// Moore-Penrose inverse of a symmetric positive semi-definite Gram, taken on
/// its Jacobi-equilibrated form `C = D^{-1/2} G D^{-1/2}` (`D = diag(G)`) so the
/// rank decision is made on a matrix whose diagonal is one: a design mixing a
/// raw intercept with a smooth basis of a very different column scale would
/// otherwise have its small-but-real directions judged against the largest
/// column's norm. A zero-diagonal column is a column with no weight on any row;
/// it is left unscaled and falls below the floor. The floor is the rounding of
/// the eigen-solve, `dim·ε·λ_max(C)`.
///
/// `D^{-1/2} C⁺ D^{-1/2}` is a generalized inverse of `G` (not its Moore-Penrose
/// inverse when `G` is singular), which is all a projection and a residual sum
/// of squares require: `G G⁻ G = G` makes both invariant to the choice.
pub fn equilibrated_pseudo_inverse(gram: &Array2<f64>) -> Option<PseudoInverse> {
    let dim = gram.nrows();
    if dim == 0 || gram.ncols() != dim || gram.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let inverse_root: Array1<f64> = gram
        .diag()
        .iter()
        .map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 1.0 })
        .collect();
    let mut equilibrated = gram.clone();
    for i in 0..dim {
        for j in 0..dim {
            equilibrated[[i, j]] *= inverse_root[i] * inverse_root[j];
        }
    }
    let symmetric = 0.5 * (&equilibrated + &equilibrated.t());
    let (eigenvalues, eigenvectors) = strict_symmetric_eigh(
        &symmetric,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        Side::Lower,
    )
    .ok()?;
    let largest = eigenvalues.iter().cloned().fold(0.0_f64, f64::max);
    if !(largest > 0.0) {
        return Some(PseudoInverse {
            inverse: Array2::zeros((dim, dim)),
            rank: 0,
            indefinite: eigenvalues.iter().any(|&eigenvalue| eigenvalue < 0.0),
        });
    }
    let floor = (dim as f64) * f64::EPSILON * largest;
    let noise = crate::basis::spectral_noise_tolerance(&eigenvalues);
    let mut scaled = eigenvectors.clone();
    let mut rank = 0usize;
    for (index, &eigenvalue) in eigenvalues.iter().enumerate() {
        let factor = if eigenvalue > floor {
            rank += 1;
            1.0 / eigenvalue
        } else {
            0.0
        };
        scaled.column_mut(index).iter_mut().for_each(|v| *v *= factor);
    }
    let mut inverse = scaled.dot(&eigenvectors.t());
    for i in 0..dim {
        for j in 0..dim {
            inverse[[i, j]] *= inverse_root[i] * inverse_root[j];
        }
    }
    inverse
        .iter()
        .all(|v| v.is_finite())
        .then_some(PseudoInverse {
            inverse,
            rank,
            indefinite: eigenvalues.iter().any(|&eigenvalue| eigenvalue < -noise),
        })
}

fn symmetrized(matrix: &Array2<f64>) -> Array2<f64> {
    (matrix + &matrix.t()) * 0.5
}

fn select(matrix: &Array2<f64>, rows: &[usize], cols: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((rows.len(), cols.len()), |(i, j)| matrix[[rows[i], cols[j]]])
}

fn select_vector(vector: &Array1<f64>, rows: &[usize]) -> Array1<f64> {
    Array1::from_shape_fn(rows.len(), |i| vector[rows[i]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::test_support::{assert_uniform, standard_normal};
    use gam_linalg::faer_ndarray::FaerCholesky;
    use gam_linalg::matrix::DenseDesignMatrix;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    #[derive(Debug, Clone, Copy)]
    enum Scale {
        Known,
        Estimated,
    }

    /// A penalized regression with an intercept, an unpenalized linear column
    /// and a penalized smooth of `x1` (the other terms), and the tested smooth of
    /// `x2` in columns `4..14`. The tested term carries two penalties, as a
    /// double-penalty smooth does: a second-difference penalty on its
    /// coefficients and the projector onto that penalty's null space
    /// `span{1, k}`, so together they shrink every direction.
    struct Design {
        x: Array2<f64>,
        weights: Array1<f64>,
        penalty: Array2<f64>,
        wiggle: Array2<f64>,
        null_space: Array2<f64>,
        term: Range<usize>,
        random_effects: Vec<Range<usize>>,
    }

    fn design(n: usize) -> Design {
        // A full-period permutation of the grid, so x2 is not a function of x1.
        design_at(&Array1::from_shape_fn(n, |i| ((i * 37) % n) as f64 / (n - 1) as f64))
    }

    fn design_at(x2: &Array1<f64>) -> Design {
        let n = x2.len();
        let x1 = Array1::from_shape_fn(n, |i| i as f64 / (n - 1) as f64);
        let term = 4..14;
        let m = term.len();
        let mut x = Array2::<f64>::zeros((n, 4 + m));
        for i in 0..n {
            x[[i, 0]] = 1.0;
            x[[i, 1]] = x1[i];
            x[[i, 2]] = (std::f64::consts::PI * x1[i]).sin();
            x[[i, 3]] = (2.0 * std::f64::consts::PI * x1[i]).cos();
            for k in 0..m {
                let t = x2[i];
                x[[i, 4 + k]] = (std::f64::consts::PI * (k + 1) as f64 * t).cos() + 0.3 * t.powi(k as i32 + 1);
            }
        }
        // Center the tested columns so the term is identified apart from the
        // intercept.
        for k in term.clone() {
            let mean = x.column(k).mean().unwrap();
            x.column_mut(k).mapv_inplace(|v| v - mean);
        }
        let mut wiggle = Array2::<f64>::zeros((m, m));
        for r in 0..m - 2 {
            let d = [1.0, -2.0, 1.0];
            for a in 0..3 {
                for b in 0..3 {
                    wiggle[[r + a, r + b]] += d[a] * d[b];
                }
            }
        }
        let null_space = {
            let (u, v) = null_space_basis(m);
            Array2::from_shape_fn((m, m), |(a, b)| u[a] * u[b] + v[a] * v[b])
        };
        let mut penalty = Array2::<f64>::zeros((4 + m, 4 + m));
        penalty[[2, 2]] = 3.0;
        penalty[[3, 3]] = 3.0;
        for a in 0..m {
            for b in 0..m {
                penalty[[4 + a, 4 + b]] = 20.0 * wiggle[[a, b]] + null_space[[a, b]];
            }
        }
        let weights = Array1::from_shape_fn(n, |i| 1.0 + (i % 3) as f64);
        Design { x, weights, penalty, wiggle, null_space, term, random_effects: Vec::new() }
    }

    /// An orthonormal basis `(constant, centered index)` of the
    /// second-difference null space in `m` coefficients.
    fn null_space_basis(m: usize) -> (Array1<f64>, Array1<f64>) {
        let constant = Array1::from_elem(m, 1.0 / (m as f64).sqrt());
        let mut slope = Array1::from_shape_fn(m, |k| k as f64 - (m - 1) as f64 / 2.0);
        let norm = slope.dot(&slope).sqrt();
        slope.mapv_inplace(|v| v / norm);
        (constant, slope)
    }

    struct Fit {
        hessian: Array2<f64>,
        gram: Array2<f64>,
        score_gram: Array2<f64>,
        working: WorkingModel,
    }

    /// The Gaussian working model of `y` at any coefficients `beta`.
    fn working_at(design: &Design, y: &Array1<f64>, beta: &Array1<f64>) -> WorkingModel {
        let eta = design.x.dot(beta);
        let scores = (y - &eta) * &design.weights;
        let weights = design.weights.view();
        let x = DesignMatrix::Dense(DenseDesignMatrix::from(design.x.clone()));
        WorkingModel::new(&x, eta.view(), weights, weights, scores.view()).expect("the model is finite")
    }

    /// The weighted penalized least-squares fit at the design's fixed λ.
    fn fit(design: &Design, y: &Array1<f64>) -> Fit {
        let wx = &design.x * &design.weights.view().insert_axis(ndarray::Axis(1));
        let gram = design.x.t().dot(&wx);
        let hessian = &gram + &design.penalty;
        let factor = hessian.cholesky(faer::Side::Lower).expect("H is positive definite");
        let working = working_at(design, y, &factor.solvevec(&wx.t().dot(y)));
        Fit { hessian, score_gram: gram.clone(), gram, working }
    }

    fn test(design: &Design, fit: &Fit, scale: Scale) -> SmoothTestResult {
        test_with(design, fit, scale, &[design.wiggle.clone(), design.null_space.clone()])
            .expect("the score test is defined")
    }

    fn test_with(
        design: &Design,
        fit: &Fit,
        scale: Scale,
        structural_penalties: &[Array2<f64>],
    ) -> Result<SmoothTestResult, SmoothScoreTestRefusal> {
        let scale = match scale {
            Scale::Known => ScoreTestScale::Known { covariance_scale: 1.0 },
            Scale::Estimated => fit.working.unpenalized_residual(&fit.working.gradient, &fit.gram)?,
        };
        smooth_score_test(SmoothScoreTestInput {
            working_moment: fit.working.moment.view(),
            penalized_hessian: &fit.hessian,
            weighted_gram: &fit.gram,
            score_gram: &fit.score_gram,
            coeff_range: design.term.clone(),
            prior: EffectPrior::Penalties(structural_penalties),
            random_effects: &design.random_effects,
            kept_prior: None,
            prior_uncertainty: None,
            scale,
        })
    }

    /// `y = 1 + 2·x1 + ε/√w` with unit dispersion: the other terms' truth is in
    /// their unpenalized span, so the residualized score has mean zero exactly
    /// and its null law is the stated one.
    fn null_response(design: &Design, rng: &mut StdRng) -> Array1<f64> {
        Array1::from_shape_fn(design.x.nrows(), |i| {
            1.0 + 2.0 * design.x[[i, 1]] + standard_normal(rng) / design.weights[i].sqrt()
        })
    }

    /// Both reference laws are uniform under the null ([`assert_uniform`]):
    /// the known scale `Σ w χ²₁` and the estimated scale over `χ²_ν/ν` on the
    /// unpenalized residual.
    #[test]
    fn the_score_test_is_uniform_under_the_null() {
        let design = design(120);
        let reps = 2000;
        for scale in [Scale::Known, Scale::Estimated] {
            let mut rng = StdRng::seed_from_u64(0x5c07e);
            let p_values: Vec<f64> = (0..reps)
                .map(|_| test(&design, &fit(&design, &null_response(&design, &mut rng)), scale).p_value)
                .collect();
            assert_uniform(&format!("{scale:?}"), p_values);
        }
    }

    /// Weights that are not inverse variances, as an expectile's are not: the
    /// noise grows fivefold along `x2`, and with the rows' true score variance in
    /// `V` the null law is still exact.
    #[test]
    fn a_score_variance_apart_from_the_weights_gives_a_uniform_p_value() {
        let n = 120;
        let design = design(n);
        let sd = Array1::from_shape_fn(n, |i| (1.6 * ((i * 37) % n) as f64 / (n - 1) as f64).exp());
        let scores = &design.x * &(&design.weights * &sd).insert_axis(ndarray::Axis(1));
        let score_gram = scores.t().dot(&scores);
        let mut rng = StdRng::seed_from_u64(0xe9);
        let p_values: Vec<f64> = (0..2000)
            .map(|_| {
                let y = Array1::from_shape_fn(n, |i| {
                    1.0 + 2.0 * design.x[[i, 1]] + sd[i] * standard_normal(&mut rng)
                });
                let fit = Fit { score_gram: score_gram.clone(), ..fit(&design, &y) };
                test(&design, &fit, Scale::Known).p_value
            })
            .collect();
        assert_uniform("score variance apart from the weights", p_values);
    }

    /// Another smooth's curve is not evidence for this one, however strongly the
    /// covariates are correlated and however hard the fit shrinks that curve.
    /// Here `x2` is `x1` plus a tenth of an unrelated grid, the truth is all in
    /// the other smooth's penalized columns, and its `λ` sits at a rail, as when
    /// the tested term absorbs the effect. A score that leaves the other term
    /// penalized rejects essentially always.
    #[test]
    fn a_shrunk_correlated_neighbour_does_not_reject_the_null() {
        let n = 120;
        let mut design = design_at(&Array1::from_shape_fn(n, |i| {
            (0.9 * i as f64 + 0.1 * ((i * 37) % n) as f64) / (n - 1) as f64
        }));
        design.penalty[[2, 2]] = 1e6;
        design.penalty[[3, 3]] = 1e6;
        for scale in [Scale::Known, Scale::Estimated] {
            let mut rng = StdRng::seed_from_u64(0xc0c);
            let p_values: Vec<f64> = (0..2000)
                .map(|_| {
                    let y = null_response(&design, &mut rng)
                        + &(&design.x.column(2) * 2.0)
                        + &(&design.x.column(3) * 1.5);
                    test(&design, &fit(&design, &y), scale).p_value
                })
                .collect();
            assert_uniform(&format!("correlated neighbour, {scale:?}"), p_values);
        }
    }

    /// A covariate that is constant within the groups of a random intercept is
    /// tested against the between-group variation: with the group effects drawn
    /// from the prior the fit holds, its p-value is uniform. As fixed effects the
    /// group columns span it, and it has no score.
    #[test]
    fn a_between_group_covariate_is_tested_beside_a_random_intercept() {
        let (groups, per_group) = (40, 4);
        let n = groups * per_group;
        let source = design_at(&Array1::from_shape_fn(n, |i| {
            (((i / per_group) * 17) % groups) as f64 / (groups - 1) as f64
        }));
        let m = source.term.len();
        let term = 1 + groups..1 + groups + m;
        let mut x = Array2::<f64>::zeros((n, term.end));
        x.column_mut(0).fill(1.0);
        for i in 0..n {
            x[[i, 1 + i / per_group]] = 1.0;
        }
        x.slice_mut(ndarray::s![.., term.clone()]).assign(&source.x.slice(ndarray::s![.., source.term.clone()]));
        let group_sd = 0.7_f64;
        let mut penalty = Array2::<f64>::zeros((term.end, term.end));
        for k in 1..=groups {
            penalty[[k, k]] = group_sd.powi(-2);
        }
        let block = source.penalty.slice(ndarray::s![source.term.clone(), source.term.clone()]).to_owned();
        penalty.slice_mut(ndarray::s![term.clone(), term.clone()]).assign(&block);
        let mut design = Design { x, penalty, term, random_effects: vec![1..1 + groups], ..source };
        let mut rng = StdRng::seed_from_u64(0x6e57);
        let mut draw = |design: &Design| {
            let effects: Vec<f64> = (0..groups).map(|_| group_sd * standard_normal(&mut rng)).collect();
            Array1::from_shape_fn(n, |i| {
                1.0 + effects[i / per_group] + standard_normal(&mut rng) / design.weights[i].sqrt()
            })
        };
        let p_values: Vec<f64> = (0..2000)
            .map(|_| {
                let y = draw(&design);
                test(&design, &fit(&design, &y), Scale::Known).p_value
            })
            .collect();
        assert_uniform("between-group covariate", p_values);

        let fitted = fit(&design, &draw(&design));
        design.random_effects.clear();
        let penalties = [design.wiggle.clone(), design.null_space.clone()];
        let refused = test_with(&design, &fitted, Scale::Known, &penalties);
        assert_eq!(refused.unwrap_err(), SmoothScoreTestRefusal::NotIdentified);
    }

    /// A real smooth effect of `x2` is detected.
    #[test]
    fn the_score_test_detects_a_smooth_effect() {
        let design = design(120);
        let reps = 200;
        let mut rng = StdRng::seed_from_u64(0xe77ec7);
        let mut rejections = 0;
        for _ in 0..reps {
            let mut y = null_response(&design, &mut rng);
            for i in 0..y.len() {
                y[i] += 0.8 * design.x[[i, 4]];
            }
            let fitted = fit(&design, &y);
            rejections += usize::from(test(&design, &fitted, Scale::Estimated).p_value <= 0.05);
        }
        assert!(rejections as f64 / reps as f64 >= 0.9, "power {rejections}/{reps}");
    }

    /// A real effect in the null space of the wiggliness penalty — the term's
    /// linear part, as in a varying coefficient `z·x` — is detected. This is the
    /// direction that inverting the summed penalty `(Σ_l S_l/‖S_l‖_F)⁻¹` all but
    /// ignores: there the smoothest wiggly directions outweigh the null space by
    /// orders of magnitude, and at this amplitude that kernel rejects 12 of 200
    /// at 0.05 where this one rejects all 200.
    #[test]
    fn the_score_test_detects_an_effect_in_the_penalty_null_space() {
        let design = design(120);
        let (_, slope) = null_space_basis(design.term.len());
        let effect = design.x.slice(ndarray::s![.., design.term.clone()]).dot(&slope);
        let reps = 200;
        let mut rng = StdRng::seed_from_u64(0x9a11);
        let mut rejections = 0;
        for _ in 0..reps {
            let y = null_response(&design, &mut rng) + &(&effect * 0.6);
            let fitted = fit(&design, &y);
            rejections += usize::from(test(&design, &fitted, Scale::Estimated).p_value <= 0.05);
        }
        assert!(rejections as f64 / reps as f64 >= 0.9, "power {rejections}/{reps}");
    }

    /// Rescaling any one structural penalty rescales its data scale `a_l`
    /// inversely, so its component `a_l S_l` and therefore neither the p-value nor the reported statistic
    /// moves, whatever scale each penalty was built at.
    #[test]
    fn the_test_does_not_depend_on_the_penalty_scales() {
        let design = design(80);
        let mut rng = StdRng::seed_from_u64(7);
        let mut y = null_response(&design, &mut rng);
        for i in 0..y.len() {
            y[i] += 0.2 * design.x[[i, 6]];
        }
        let fitted = fit(&design, &y);
        let base = test(&design, &fitted, Scale::Estimated);
        let scaled = test_with(
            &design,
            &fitted,
            Scale::Estimated,
            &[&design.wiggle * 37.0, &design.null_space * 0.02],
        )
        .expect("the score test is defined");
        assert!((base.p_value - scaled.p_value).abs() <= 1e-10, "{base:?} vs {scaled:?}");
        assert!((base.statistic - scaled.statistic).abs() <= 1e-9 * base.statistic, "{base:?} vs {scaled:?}");
        assert!((base.ref_df - scaled.ref_df).abs() <= 1e-9 * base.ref_df, "{base:?} vs {scaled:?}");
    }

    /// A column with next to no data puts its penalty on a data scale ten decades under the other
    /// penalty's. Each still governs directions of its own, so the test is that of the term without
    /// the column. In the sum of the two, the smaller one's lightest direction is under the rounding
    /// of the larger, and a test that inverts the sum is refused.
    #[test]
    fn a_penalty_on_a_far_smaller_data_scale_keeps_its_directions() {
        let mut full = design(100);
        full.x.column_mut(full.term.end - 1).mapv_inplace(|v| 1e-5 * v);
        let mut short = design(100);
        short.term.end -= 1;
        let end = short.term.end;
        short.x = full.x.slice(ndarray::s![.., ..end]).to_owned();
        short.penalty = full.penalty.slice(ndarray::s![..end, ..end]).to_owned();
        let mut rng = StdRng::seed_from_u64(0xda7a);
        let y = null_response(&full, &mut rng) + &(&full.x.column(6) * 0.2);
        let charges: [fn(usize) -> f64; 2] =
            [|k| [0.0, 1e-7].get(k).copied().unwrap_or(1.0), |k| f64::from(k == 0)];
        let [a, b] = [&full, &short].map(|design| {
            let penalties =
                charges.map(|charge| Array2::from_diag(&Array1::from_shape_fn(design.term.len(), charge)));
            test_with(design, &fit(design, &y), Scale::Known, &penalties).expect("the score test is defined")
        });
        assert!((a.p_value - b.p_value).abs() <= 1e-9, "{a:?} vs {b:?}");
        assert!((a.statistic - b.statistic).abs() <= 1e-8 * a.statistic, "{a:?} vs {b:?}");
        assert_eq!(a.ref_df, b.ref_df);
    }

    /// Two other columns that differ by a ten-thousandth of a tested one span the same space as one of
    /// them and the tested one, so the test is the same beside either pair. The tested column has no
    /// score of its own left. Beside the nearly equal pair its variance is a difference of numbers
    /// 1e8 times as large, and its rounding was read as a direction of the term, or as an indefinite
    /// covariance.
    #[test]
    fn nearly_equal_neighbours_leave_no_direction_of_rounding() {
        let mut nearly_equal = design(100);
        let tested = nearly_equal.x.column(4).to_owned();
        let mixed = &nearly_equal.x.column(2) + &(&tested * 1e-4);
        nearly_equal.x.column_mut(3).assign(&mixed);
        let mut apart = design(100);
        apart.x.column_mut(3).assign(&tested);
        let mut rng = StdRng::seed_from_u64(0xc011);
        let y = null_response(&apart, &mut rng) + &(&apart.x.column(6) * 0.2);
        let [a, b] = [&nearly_equal, &apart].map(|design| test(design, &fit(design, &y), Scale::Known));
        assert_eq!(b.ref_df, (apart.term.len() - 1) as f64);
        assert_eq!(a.ref_df, b.ref_df);
        assert!((a.p_value - b.p_value).abs() <= 1e-6, "{a:?} vs {b:?}");
        assert!((a.statistic - b.statistic).abs() <= 1e-6 * a.statistic, "{a:?} vs {b:?}");
    }

    /// Two centerings of one smooth are one model: `X₂ = X₁ + 1·cᵀ` on the term
    /// columns, with the intercept absorbing the constant. The weighted fit's
    /// residual is orthogonal to the intercept in the weighted metric, so the
    /// score moves by nothing and the test is the same in both gauges. This is
    /// the frequency-weights versus duplicated-rows case, where the sum-to-zero
    /// constraint is taken over different row multisets.
    #[test]
    fn the_test_does_not_depend_on_the_smooth_centering() {
        let first = design(90);
        let mut second = design(90);
        let c = [0.3, -0.2, 0.15, 0.05, -0.4, 0.1, 0.25, -0.05, 0.2, -0.3];
        for (k, shift) in second.term.clone().zip(c) {
            second.x.column_mut(k).mapv_inplace(|v| v + shift);
        }
        let mut rng = StdRng::seed_from_u64(11);
        let mut y = null_response(&first, &mut rng);
        for i in 0..y.len() {
            y[i] += 0.3 * first.x[[i, 5]];
        }
        let a = test(&first, &fit(&first, &y), Scale::Estimated);
        let b = test(&second, &fit(&second, &y), Scale::Estimated);
        assert!((a.p_value - b.p_value).abs() <= 1e-9, "{a:?} vs {b:?}");
        assert!((a.statistic - b.statistic).abs() <= 1e-8 * a.statistic, "{a:?} vs {b:?}");
    }

    /// The same smooth in a second coefficient chart, `β = T·γ`: term columns
    /// `X·T` and every penalty `TᵀST`.
    fn in_chart(source: &Design, chart: &Array2<f64>) -> Design {
        let mut moved = design(source.x.nrows());
        let term = source.term.clone();
        let columns = source.x.slice(ndarray::s![.., term.clone()]).dot(chart);
        moved.x.slice_mut(ndarray::s![.., term.clone()]).assign(&columns);
        let congruent = |penalty: &Array2<f64>| chart.t().dot(&penalty.dot(chart));
        moved.wiggle = congruent(&source.wiggle);
        moved.null_space = congruent(&source.null_space);
        let block = &(&moved.wiggle * 20.0) + &moved.null_space;
        moved.penalty.slice_mut(ndarray::s![term.clone(), term]).assign(&block);
        moved
    }

    /// A coefficient chart is not a property of the smooth: `β = T·γ` fits
    /// the same curve with the same penalty, so the test must return the same
    /// p-value and statistic. The Euclidean pseudo-inverse `S_l⁺` does not
    /// transform with the chart once the penalty ranges are not orthogonal in
    /// it; on this chart it moved the statistic from 3.39 on 3.28 reference df
    /// to 2.49 on 2.57. The components of a penalty that separates the block do
    /// transform with it.
    #[test]
    fn the_test_does_not_depend_on_the_coefficient_chart() {
        let first = design(100);
        let m = first.term.len();
        let chart = Array2::from_shape_fn((m, m), |(a, b)| match a.cmp(&b) {
            std::cmp::Ordering::Equal => 1.0 + 0.1 * a as f64,
            std::cmp::Ordering::Less => 0.4 / (b - a) as f64,
            std::cmp::Ordering::Greater => 0.0,
        });
        let second = in_chart(&first, &chart);
        let (_, slope) = null_space_basis(m);
        let linear = first.x.slice(ndarray::s![.., first.term.clone()]).dot(&slope);
        let mut rng = StdRng::seed_from_u64(0xc4a27);
        let mut y = null_response(&first, &mut rng);
        for i in 0..y.len() {
            y[i] += 0.25 * linear[i] + 0.2 * first.x[[i, 6]];
        }
        let a = test(&first, &fit(&first, &y), Scale::Estimated);
        let b = test(&second, &fit(&second, &y), Scale::Estimated);
        assert!((a.p_value - b.p_value).abs() <= 1e-9, "{a:?} vs {b:?}");
        assert!((a.statistic - b.statistic).abs() <= 1e-8 * a.statistic, "{a:?} vs {b:?}");
        // Without the second penalty the component of the free directions has to move with it.
        let free = |design: &Design| {
            test_with(design, &fit(design, &y), Scale::Estimated, &[design.wiggle.clone()])
                .expect("a test")
                .p_value
        };
        assert!((free(&first) - free(&second)).abs() <= 1e-9, "{} vs {}", free(&first), free(&second));
    }

    /// Penalties that share directions, as a tensor product's marginal
    /// penalties do, admit no exact split into independent components, and
    /// the test must still not depend on the chart. Here a first-difference
    /// penalty overlaps the second-difference one on every wiggly direction.
    /// The Euclidean pseudo-inverse of each penalty does not transform with
    /// the chart; each penalty's share of the data-scaled prior covariance
    /// does.
    #[test]
    fn overlapping_penalties_do_not_depend_on_the_coefficient_chart() {
        let first = design(100);
        let m = first.term.len();
        let mut slope_penalty = Array2::<f64>::zeros((m, m));
        for r in 0..m - 1 {
            let d = [-1.0, 1.0];
            for a in 0..2 {
                for b in 0..2 {
                    slope_penalty[[r + a, r + b]] += d[a] * d[b];
                }
            }
        }
        let chart = Array2::from_shape_fn((m, m), |(a, b)| match a.cmp(&b) {
            std::cmp::Ordering::Equal => 1.0 + 0.1 * a as f64,
            std::cmp::Ordering::Less => 0.4 / (b - a) as f64,
            std::cmp::Ordering::Greater => 0.0,
        });
        let second = in_chart(&first, &chart);
        let moved_slope_penalty = chart.t().dot(&slope_penalty.dot(&chart));
        let mut rng = StdRng::seed_from_u64(0x0e71a9);
        let mut y = null_response(&first, &mut rng);
        for i in 0..y.len() {
            y[i] += 0.2 * first.x[[i, 6]] - 0.15 * first.x[[i, 9]];
        }
        let a = test_with(
            &first,
            &fit(&first, &y),
            Scale::Estimated,
            &[first.wiggle.clone(), slope_penalty, first.null_space.clone()],
        )
        .expect("the score test is defined");
        let b = test_with(
            &second,
            &fit(&second, &y),
            Scale::Estimated,
            &[second.wiggle.clone(), moved_slope_penalty, second.null_space.clone()],
        )
        .expect("the score test is defined");
        assert!((a.p_value - b.p_value).abs() <= 1e-9, "{a:?} vs {b:?}");
        assert!((a.statistic - b.statistic).abs() <= 1e-8 * a.statistic, "{a:?} vs {b:?}");
        assert!((a.ref_df - b.ref_df).abs() <= 1e-8 * a.ref_df, "{a:?} vs {b:?}");
    }

    /// A null-space ridge charges functionals of the curve, and the row of a
    /// functional need not be the null function it pins down: the B-spline
    /// ridge charges the mean slope through the end coefficients. Here each row
    /// is a null function plus one of the roughest wiggly directions. The ridge
    /// still shrinks exactly the wiggliness null space, so the null-space
    /// component still covaries along the null functions, and the linear effect
    /// below is found. Its pseudo-inverse instead points along the rows, mostly
    /// wiggly, and found the effect in 62 of 200 fits at 0.05.
    #[test]
    fn a_ridge_along_a_functional_still_tests_the_null_space() {
        let mut design = design(120);
        let m = design.term.len();
        let (constant, slope) = null_space_basis(m);
        let (_, wiggly) = design.wiggle.eigh(faer::Side::Lower).expect("the wiggliness penalty is symmetric");
        let rows = [&constant + &(&wiggly.column(m - 1) * 3.0), &slope + &(&wiggly.column(m - 2) * 3.0)];
        design.null_space = Array2::from_shape_fn((m, m), |(a, b)| rows.iter().map(|row| row[a] * row[b]).sum());
        let block = &(&design.wiggle * 20.0) + &design.null_space;
        let term = design.term.clone();
        design.penalty.slice_mut(ndarray::s![term.clone(), term]).assign(&block);
        let effect = design.x.slice(ndarray::s![.., design.term.clone()]).dot(&slope);
        let reps = 200;
        let mut rng = StdRng::seed_from_u64(0xe4d5);
        let mut rejections = 0;
        for _ in 0..reps {
            let y = null_response(&design, &mut rng) + &(&effect * 0.6);
            let fitted = fit(&design, &y);
            rejections += usize::from(test(&design, &fitted, Scale::Estimated).p_value <= 0.05);
        }
        assert!(rejections as f64 / reps as f64 >= 0.9, "power {rejections}/{reps}");
    }

    /// Without the null-space penalty, or without any, the directions that no penalty shrinks are
    /// tested with the rest of the term: the null law stays exact, and a straight line, which lies
    /// in them, is found.
    #[test]
    fn directions_no_penalty_shrinks_are_part_of_the_test() {
        let mut design = design(120);
        let term = design.term.clone();
        let (_, slope) = null_space_basis(term.len());
        let effect = design.x.slice(ndarray::s![.., term.clone()]).dot(&slope);
        for penalties in [vec![design.wiggle.clone()], Vec::new()] {
            let count = penalties.len();
            let block = penalties.iter().fold(Array2::<f64>::zeros((term.len(), term.len())), |sum, s| sum + s * 20.0);
            design.penalty.slice_mut(ndarray::s![term.clone(), term.clone()]).assign(&block);
            let mut rng = StdRng::seed_from_u64(3);
            let mut p_values = |size: f64, reps: usize| -> Vec<f64> {
                (0..reps)
                    .map(|_| {
                        let y = null_response(&design, &mut rng) + &(&effect * size);
                        test_with(&design, &fit(&design, &y), Scale::Estimated, &penalties)
                            .expect("a test")
                            .p_value
                    })
                    .collect()
            };
            assert_uniform(&format!("{count} penalties"), p_values(0.0, 2000));
            let found = p_values(0.6, 200).iter().filter(|&&p| p <= 0.05).count();
            assert!(found >= 160, "{count} penalties: a straight line is found in {found} of 200 fits");
        }
    }

    /// An observed-information curvature need not be positive semi-definite —
    /// a location-scale fit's joint `H − S(λ)` is indefinite away from a
    /// log-concave likelihood. Where it leaves the term's score covariance
    /// with a negative eigenvalue the score has no variance law, and the test
    /// is refused rather than computed on the positive part of the spectrum.
    #[test]
    fn an_indefinite_score_covariance_is_refused() {
        let design = design(60);
        let mut rng = StdRng::seed_from_u64(13);
        let mut fitted = fit(&design, &null_response(&design, &mut rng));
        let term = design.term.clone();
        let shift = 100.0 * fitted.gram.diag().sum();
        for k in term {
            fitted.gram[[k, k]] -= shift;
            fitted.score_gram[[k, k]] -= shift;
        }
        let refused = test_with(
            &design,
            &fitted,
            Scale::Known,
            &[design.wiggle.clone(), design.null_space.clone()],
        );
        assert_eq!(refused.unwrap_err(), SmoothScoreTestRefusal::IndefiniteCurvature);
    }

    /// A constrained fit reports coefficients that solve no penalized normal
    /// equations. The working model is the same at every `β̂`, so the test is too.
    #[test]
    fn the_test_does_not_depend_on_where_the_fit_left_the_coefficients() {
        let design = design(80);
        let mut rng = StdRng::seed_from_u64(21);
        let y = null_response(&design, &mut rng) + &(&design.x.column(5) * 0.3);
        let fitted = fit(&design, &y);
        let base = test(&design, &fitted, Scale::Estimated);
        let elsewhere = Array1::from_shape_fn(design.x.ncols(), |j| 0.1 * j as f64 - 0.4);
        let moved = Fit { working: working_at(&design, &y, &elsewhere), ..fitted };
        let moved = test(&design, &moved, Scale::Estimated);
        assert!((base.p_value - moved.p_value).abs() <= 1e-8, "{base:?} vs {moved:?}");
        assert!((base.statistic - moved.statistic).abs() <= 1e-7 * base.statistic, "{base:?} vs {moved:?}");
    }

    /// The test of columns `term` of `x` as independent effects, with unit
    /// weights and an estimated scale.
    fn independent_effects(x: &Array2<f64>, y: &Array1<f64>, term: Range<usize>) -> SmoothTestResult {
        let ones = Array1::ones(x.nrows());
        let design = DesignMatrix::Dense(DenseDesignMatrix::from(x.clone()));
        let zero = Array1::zeros(x.nrows());
        let working = WorkingModel::new(&design, zero.view(), ones.view(), ones.view(), y.view())
            .expect("the model is finite");
        let gram = x.t().dot(x);
        smooth_score_test(SmoothScoreTestInput {
            working_moment: working.moment.view(),
            penalized_hessian: &gram,
            weighted_gram: &gram,
            score_gram: &gram,
            coeff_range: term,
            prior: EffectPrior::Independent,
            random_effects: &[],
            kept_prior: None,
            prior_uncertainty: None,
            scale: working.unpenalized_residual(&working.gradient, &gram).expect("the residual is resolved"),
        })
        .expect("the test is defined")
    }

    #[test]
    fn a_balanced_factor_has_the_one_way_anova_f_test() {
        let (levels, per_level) = (6, 10);
        let n = levels * per_level;
        let mut rng = StdRng::seed_from_u64(7);
        let y = Array1::from_shape_fn(n, |i| 0.3 * (i % levels) as f64 + standard_normal(&mut rng));
        let x = Array2::from_shape_fn((n, 1 + levels), |(i, j)| f64::from(j == 0 || j == 1 + i % levels));
        let means = Array1::from_shape_fn(levels, |l| {
            (0..per_level).map(|k| y[l + k * levels]).sum::<f64>() / per_level as f64
        });
        let grand = y.sum() / n as f64;
        let between: f64 = means.iter().map(|m| per_level as f64 * (m - grand).powi(2)).sum();
        let within: f64 = (0..n).map(|i| (y[i] - means[i % levels]).powi(2)).sum();
        let (df1, df2) = ((levels - 1) as f64, (n - levels) as f64);
        let f = between / df1 / (within / df2);
        let test = independent_effects(&x, &y, 1..1 + levels);
        let expected = gam_math::probability::fisher_snedecor_sf(f, df1, df2);
        assert_eq!(test.ref_df, df1);
        assert_eq!(test.signed_root, None);
        assert!((test.statistic / (f * df1) - 1.0).abs() <= 1e-8, "{test:?} vs F {f}");
        assert!((test.p_value / expected - 1.0).abs() <= 1e-7, "{test:?} vs {expected}");
    }

    /// One column is tested by the partial `t` of its unpenalized slope, sign
    /// included, whatever slope a ridge left (gam#3573).
    #[test]
    fn one_column_has_the_partial_t_test() {
        let n = 80;
        let mut rng = StdRng::seed_from_u64(41);
        let mut x = Array2::ones((n, 3));
        for i in 0..n {
            x[[i, 1]] = rng.random::<f64>();
            x[[i, 2]] = x[[i, 1]].powi(2) + 0.5 * rng.random::<f64>();
        }
        let y = Array1::from_shape_fn(n, |i| 0.5 + x[[i, 1]] - 0.7 * x[[i, 2]] + standard_normal(&mut rng));
        let factor = x.t().dot(&x).cholesky(Side::Lower).expect("X has full column rank");
        let slopes = factor.solvevec(&x.t().dot(&y));
        let residual = &y - &x.dot(&slopes);
        let df = (n - 3) as f64;
        let variance = factor.solvevec(&Array1::from(vec![0.0, 0.0, 1.0]))[2] * residual.dot(&residual) / df;
        let t = slopes[2] / variance.sqrt();
        let test = independent_effects(&x, &y, 2..3);
        let expected = gam_math::probability::student_t_two_sided_probability(t, df);
        let root = test.signed_root.expect("one column has a sign");
        assert!((root / t - 1.0).abs() <= 1e-8, "{test:?} vs t {t}");
        assert!((test.p_value / expected - 1.0).abs() <= 1e-7, "{test:?} vs {expected}");
    }

    /// A slope between ten balanced groups has the `t` test of the ten group means, on eight
    /// degrees of freedom, when the test counts how well REML knows both variances. With the
    /// variance between groups taken as known it has the 90 of the rows within groups.
    #[test]
    fn a_slope_between_balanced_groups_has_the_t_test_of_the_group_means() {
        let (groups, per_group) = (10, 10);
        let n = groups * per_group;
        let mut rng = StdRng::seed_from_u64(5);
        let effects: Vec<f64> = (0..groups).map(|_| 0.8 * standard_normal(&mut rng)).collect();
        let place = |g: usize| ((g * 7) % groups) as f64;
        let y = Array1::from_shape_fn(n, |i| {
            let g = i % groups;
            effects[g] + 0.3 * place(g) + standard_normal(&mut rng)
        });
        let means = Array1::from_shape_fn(groups, |g| {
            (0..per_group).map(|k| y[g + k * groups]).sum::<f64>() / per_group as f64
        });
        let centre = (groups - 1) as f64 / 2.0;
        let spread: f64 = (0..groups).map(|g| (place(g) - centre).powi(2)).sum();
        let slope = (0..groups).map(|g| (place(g) - centre) * means[g]).sum::<f64>() / spread;
        let level = means.sum() / groups as f64;
        let df = (groups - 2) as f64;
        let between: f64 =
            (0..groups).map(|g| (means[g] - level - slope * (place(g) - centre)).powi(2)).sum::<f64>() / df;
        let t = slope / (between / spread).sqrt();
        let within = (0..n).map(|i| (y[i] - means[i % groups]).powi(2)).sum::<f64>() / (n - groups) as f64;

        // REML for a balanced design: the variance of a row's group mean, times the group's size,
        // over the variance within groups.
        let ratio = per_group as f64 * between / within;
        assert!(ratio > 1.0, "the variance between groups is positive");
        let ridge = per_group as f64 / (ratio - 1.0);
        let share = (ratio - 1.0) / ratio;
        let contrasts = (n - 2) as f64;
        let variance = 2.0 / (df * share.powi(2) * (1.0 - df / contrasts));
        let prior = PriorUncertainty {
            strengths: vec![PriorStrength {
                columns: (1..=groups).collect(),
                precision: PriorPrecision::Ridge(ridge),
            }],
            covariance: Array2::from_elem((1, 1), variance),
            with_scale: Array1::from_elem(1, variance * df * share / contrasts),
        };

        let x = Array2::from_shape_fn((n, groups + 2), |(i, j)| match j {
            0 => 1.0,
            j if j <= groups => f64::from(j == 1 + i % groups),
            _ => place(i % groups),
        });
        let (ones, zero) = (Array1::ones(n), Array1::zeros(n));
        let design = DesignMatrix::Dense(DenseDesignMatrix::from(x.clone()));
        let working = WorkingModel::new(&design, zero.view(), ones.view(), ones.view(), y.view())
            .expect("the model is finite");
        let gram = x.t().dot(&x);
        let mut hessian = gram.clone();
        for level in 1..=groups {
            hessian[[level, level]] += ridge;
        }
        let test = |prior_uncertainty: Option<&PriorUncertainty>| {
            smooth_score_test(SmoothScoreTestInput {
                working_moment: working.moment.view(),
                penalized_hessian: &hessian,
                weighted_gram: &gram,
                score_gram: &gram,
                coeff_range: groups + 1..groups + 2,
                prior: EffectPrior::Independent,
                random_effects: &[1..groups + 1],
                kept_prior: None,
                prior_uncertainty,
                scale: working.unpenalized_residual(&working.gradient, &gram).expect("the residual is resolved"),
            })
            .expect("the test is defined")
        };
        let counted = test(Some(&prior));
        let root = counted.signed_root.expect("one column has a sign");
        assert!((root / t - 1.0).abs() <= 1e-8, "{counted:?} vs t {t}");
        let two_sided = gam_math::probability::student_t_two_sided_probability;
        for (test, df) in [(counted, df), (test(None), (n - groups) as f64)] {
            let expected = two_sided(t, df);
            assert!((test.p_value / expected - 1.0).abs() <= 1e-7, "{test:?} vs {expected} on {df}");
        }

        // A level without rows, added to the fit, changes nothing.
        let mut grown = prior;
        grown.insert_coefficient(groups + 1);
        assert_eq!(grown.strengths[0].columns, (1..=groups).collect::<Vec<_>>());
        grown.insert_coefficient(1);
        assert_eq!(grown.strengths[0].columns, (2..=groups + 1).collect::<Vec<_>>());
    }

    /// A model with as many columns as rows leaves no residual to estimate a
    /// scale from.
    #[test]
    fn a_saturated_fit_has_no_estimated_scale() {
        let design = design(60);
        let mut rng = StdRng::seed_from_u64(5);
        let fitted = fit(&design, &null_response(&design, &mut rng));
        let saturated = WorkingModel { rows: design.x.ncols(), ..fitted.working };
        assert_eq!(
            saturated.unpenalized_residual(&saturated.gradient, &fitted.gram).unwrap_err(),
            SmoothScoreTestRefusal::ResidualDfUnavailable
        );
    }

    /// `D′ = ‖z − Xβ̂‖²_W − dᵀG⁺d` is the residual of the unpenalized weighted
    /// least-squares fit on the same design, read off the penalized fit, and
    /// `ν = n − rank(X)`.
    #[test]
    fn the_scale_is_the_unpenalized_residual() {
        let design = design(40);
        let mut rng = StdRng::seed_from_u64(0xd1);
        let y = null_response(&design, &mut rng);
        let fitted = fit(&design, &y);
        let scale = fitted.working.unpenalized_residual(&fitted.working.gradient, &fitted.gram).expect("the residual is resolved");
        let ScoreTestScale::Estimated { deviance, df } = scale else {
            panic!("the residual estimates the scale");
        };
        let wx = &design.x * &design.weights.view().insert_axis(ndarray::Axis(1));
        let unpenalized = fitted
            .gram
            .cholesky(faer::Side::Lower)
            .expect("X has full column rank")
            .solvevec(&wx.t().dot(&y));
        let residual = &y - &design.x.dot(&unpenalized);
        let rss: f64 = residual.iter().zip(design.weights.iter()).map(|(r, w)| w * r * r).sum();
        assert_eq!(df, (design.x.nrows() - design.x.ncols()) as f64);
        assert!((deviance - rss).abs() <= 1e-9 * rss, "D′ {deviance} vs unpenalized RSS {rss}");
    }

    /// The units of a column are not a property of the model: the linear
    /// column `x1` recorded `2¹²` times finer, `X → X·T` with `T = diag(t)`, is
    /// the same fit with `G → TGT`, `Xᵀu → T·Xᵀu` and the same row norm. The scale is a power of two, so each of those is exact in IEEE
    /// arithmetic and the Jacobi-equilibrated Gram the rank is decided on is
    /// bitwise the same matrix: `(D′, ν)` must be bitwise equal, with `ν = n − p`.
    /// Judged against the raw `λ_max(G)`, this rescaling alone dropped one of the
    /// fourteen ranks (gam#4415).
    #[test]
    fn the_scale_does_not_depend_on_the_units_of_a_column() {
        let design = design(40);
        let mut rng = StdRng::seed_from_u64(0x4415);
        let fitted = fit(&design, &null_response(&design, &mut rng));
        // Both charts are built the same way, so every product runs on arrays
        // of one memory layout and the only difference is the exact scaling.
        let in_units = |units: &Array1<f64>| {
            let gram = Array2::from_shape_fn(fitted.gram.dim(), |(a, b)| units[a] * fitted.gram[[a, b]] * units[b]);
            let working = WorkingModel { gradient: &fitted.working.gradient * units, ..fitted.working.clone() };
            working.unpenalized_residual(&working.gradient, &gram).expect("the residual is resolved")
        };
        let mut units = Array1::<f64>::ones(design.x.ncols());
        let base = in_units(&units);
        units[1] = 4096.0;
        let rescaled = in_units(&units);
        assert_eq!(base, rescaled);
    }

    /// At small `n` with the other terms penalized, the penalized residual
    /// `‖z − Xβ̂‖²_W/(n − edf)` is not independent of the score, and its
    /// `χ²_{n−edf}` reference over-states the denominator's precision: the
    /// test rejected 11.7% at 0.10 and 5.8% at 0.05 here (gam#3832). The
    /// unpenalized residual is independent of the score exactly, so the size
    /// holds at any `n`: 10.1%, 5.0% and 0.95% at 0.10, 0.05 and 0.01.
    #[test]
    fn the_estimated_scale_is_calibrated_at_small_n() {
        let design = small_n_design();
        let reps = 8000;
        let mut rng = StdRng::seed_from_u64(0x3832);
        let p_values: Vec<f64> = (0..reps)
            .map(|_| {
                test(&design, &fit(&design, &null_response(&design, &mut rng)), Scale::Estimated)
                    .p_value
            })
            .collect();
        assert_uniform("estimated scale, n = 32", p_values);
    }

    /// The small-`n` fixture of gam#3832: 32 rows, 14 columns, the other
    /// smooth's two columns only lightly penalized, so `ν = 32 − 14 = 18` and
    /// the penalized fit spends a partial edf on every shrunk direction.
    fn small_n_design() -> Design {
        let mut design = design(32);
        design.penalty[[2, 2]] = 0.5;
        design.penalty[[3, 3]] = 0.5;
        design
    }

    /// The power direction at small `n`: the D′ reference spends
    /// `rank(X) − edf` fewer denominator degrees of freedom than the penalized
    /// `n − edf`, and that price must not cost the test its power. With common
    /// random noise across amplitudes, the rejection rate at 0.05 exceeds the
    /// level by more than three Monte-Carlo standard errors at every positive
    /// amplitude, never decreases as the smooth effect of `x2` grows, and
    /// reaches 0.9.
    #[test]
    fn the_estimated_scale_keeps_its_power_at_small_n() {
        let design = small_n_design();
        let reps = 400;
        let level = 0.05;
        let mcse = (level * (1.0 - level) / reps as f64).sqrt();
        let effect = design.x.column(4).to_owned();
        let mut previous = 0.0;
        for amplitude in [1.0, 2.0, 4.0] {
            let mut rng = StdRng::seed_from_u64(0x3832_0001);
            let rejections = (0..reps)
                .filter(|_| {
                    let y = null_response(&design, &mut rng) + &(&effect * amplitude);
                    test(&design, &fit(&design, &y), Scale::Estimated).p_value <= level
                })
                .count();
            let power = rejections as f64 / reps as f64;
            assert!(power > level + 3.0 * mcse, "power {power} at amplitude {amplitude}");
            assert!(power >= previous, "power fell to {power} from {previous} at amplitude {amplitude}");
            previous = power;
        }
        assert!(previous >= 0.9, "power {previous} at the largest amplitude");
    }

    /// A row of weight zero is an absent row: it adds nothing to `D′` and no
    /// degree of freedom to `ν = n⁺ − rank(G)`, so appending one leaves the
    /// p-value where the fit without it put it.
    #[test]
    fn a_zero_weight_row_is_an_absent_row() {
        let mut padded = design(33);
        padded.weights[32] = 0.0;
        let trimmed = Design {
            x: padded.x.slice(ndarray::s![..32, ..]).to_owned(),
            weights: padded.weights.slice(ndarray::s![..32]).to_owned(),
            penalty: padded.penalty.clone(),
            wiggle: padded.wiggle.clone(),
            null_space: padded.null_space.clone(),
            term: padded.term.clone(),
            random_effects: Vec::new(),
        };
        let mut rng = StdRng::seed_from_u64(0x3832_0002);
        let mut y = null_response(&padded, &mut rng);
        // The absent row's response is arbitrary; a large one shows it is unread.
        y[32] = 1.0e3;
        let with_row = fit(&padded, &y);
        let without_row = fit(&trimmed, &y.slice(ndarray::s![..32]).to_owned());
        assert_eq!(with_row.working.rows, 32);
        let p_with = test(&padded, &with_row, Scale::Estimated).p_value;
        let p_without = test(&trimmed, &without_row, Scale::Estimated).p_value;
        assert!((p_with - p_without).abs() <= 1e-10, "p {p_with} with the row, {p_without} without");
    }

    /// Forty rows with an intercept, a slope and a smooth of 26 cosines. The first cosine is free, and
    /// the others are penalized by the fourth power of their frequency.
    struct BesideALargeSmooth {
        x: Array2<f64>,
        gram: Array2<f64>,
        hessian: Array2<f64>,
        smooth: NeighbourSmooth,
    }

    impl BesideALargeSmooth {
        fn new() -> Self {
            let (n, waves) = (40, 26);
            let mut rng = StdRng::seed_from_u64(19);
            let mut x = Array2::ones((n, 2 + waves));
            for i in 0..n {
                x[[i, 1]] = 2.0 * rng.random::<f64>() - 1.0;
                for wave in 1..=waves {
                    let turns = std::f64::consts::PI * (i as f64 + 0.5) / n as f64;
                    x[[i, 1 + wave]] = (wave as f64 * turns).cos();
                }
            }
            let gram = x.t().dot(&x);
            let charge = |wave: usize| if wave == 1 { 0.0 } else { (wave as f64).powi(4) };
            let shape = Array2::from_diag(&Array1::from_shape_fn(waves, |k| charge(k + 1)));
            let mut hessian = gram.clone();
            hessian.slice_mut(ndarray::s![2.., 2..]).scaled_add(1.0, &shape);
            // At this strength the data determine the second cosine more than the prior does, and it
            // alone. A basis of the starting size on forty rows bends in four ways.
            let smooth = NeighbourSmooth { columns: 2..2 + waves, shape, projected: 4 };
            Self { x, gram, hessian, smooth }
        }

        /// The p-value of the slope with the smooth projected out whole, and with its prior kept, for a
        /// response whose bends are drawn from that prior.
        fn p_values(&self, slope: f64, rng: &mut StdRng) -> [f64; 2] {
            let ones = Array1::ones(self.x.nrows());
            let truth = Array1::from_shape_fn(self.x.ncols(), |j| match j {
                1 => slope,
                0 | 2 => 2.0,
                _ => standard_normal(rng) / ((j - 1) as f64).powi(2),
            });
            let y = self.x.dot(&truth) + Array1::from_shape_fn(ones.len(), |_| standard_normal(rng));
            let factor = self.hessian.cholesky(Side::Lower).expect("H is positive definite");
            let beta = factor.solvevec(&self.x.t().dot(&y));
            let eta = self.x.dot(&beta);
            let design = DesignMatrix::Dense(DenseDesignMatrix::from(self.x.clone()));
            let scores = &y - &eta;
            let working = WorkingModel::new(&design, eta.view(), ones.view(), ones.view(), scores.view())
                .expect("the model is finite");
            let smooth = std::slice::from_ref(&self.smooth);
            let kept = KeptPrior::beside(&(1..2), smooth, &self.hessian, &self.gram)
                .expect("the fit is consistent");
            assert_eq!(kept.as_ref().map(|kept| kept.bends), Some(26 - 1 - 4));
            [None, kept.as_ref()].map(|kept| {
                let prior = kept.map(|kept| (kept, &beta));
                let scale = working.residual_beside(&working.gradient, &self.gram, prior);
                smooth_score_test(SmoothScoreTestInput {
                    working_moment: working.moment.view(),
                    penalized_hessian: &self.hessian,
                    weighted_gram: &self.gram,
                    score_gram: &self.gram,
                    coeff_range: 1..2,
                    prior: EffectPrior::Independent,
                    random_effects: &[],
                    kept_prior: kept,
                    prior_uncertainty: None,
                    scale: scale.expect("the residual is resolved"),
                })
                .expect("the slope is testable")
                .p_value
            })
        }
    }

    /// The bends that keep their prior are noise of a known covariance, so the law stays exact.
    #[test]
    fn a_large_smooth_beside_a_slope_leaves_its_p_value_uniform() {
        let fit = BesideALargeSmooth::new();
        let mut rng = StdRng::seed_from_u64(0x13);
        let p_values: Vec<f64> = (0..2000).map(|_| fit.p_values(0.0, &mut rng)[1]).collect();
        assert_uniform("a slope beside a large smooth", p_values);
    }

    /// Projected out whole, 26 cosines take most of what forty rows say about a slope.
    #[test]
    fn a_large_smooth_does_not_hide_a_slope() {
        let fit = BesideALargeSmooth::new();
        let mut rng = StdRng::seed_from_u64(0x14);
        let mut found = [0, 0];
        for _ in 0..400 {
            let p_values = fit.p_values(1.2, &mut rng);
            found.iter_mut().zip(p_values).for_each(|(found, p)| *found += usize::from(p < 0.05));
        }
        assert!(found[1] >= 340 && found[1] > found[0], "found {found:?} of 400, whole and kept");
    }

    /// A basis of the starting size is projected out whole, whatever its strength.
    #[test]
    fn a_smooth_of_the_starting_size_keeps_no_prior() {
        let fit = BesideALargeSmooth::new();
        let small = NeighbourSmooth {
            columns: 2..7,
            shape: fit.smooth.shape.slice(ndarray::s![..5, ..5]).to_owned(),
            projected: 4,
        };
        let first = ndarray::s![..7, ..7];
        let gram = fit.gram.slice(first).to_owned();
        for strength in [1.0, 1e6] {
            let mut hessian = gram.clone();
            hessian.slice_mut(ndarray::s![2.., 2..]).scaled_add(strength, &small.shape);
            let kept = KeptPrior::beside(&(1..2), std::slice::from_ref(&small), &hessian, &gram);
            assert!(kept.expect("the fit is consistent").is_none(), "strength {strength}");
        }
    }
}
