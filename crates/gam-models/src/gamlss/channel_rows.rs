//! Derivatives of a likelihood whose row `i` sees the coefficients only through
//! `K` channels `η_c = X_c[i]·β_c`.
//!
//! A family supplies the row's gradient `g`, Hessian `H` and contracted third and
//! fourth derivatives `T[·]`, `F[·,·]` in its channels. Along coefficient
//! directions `u`, `v`, with `w = X u` and `w̃ = X v`,
//!
//! ```text
//! s = Xᵀ g,   H = Xᵀ H X,   D_u H = Xᵀ T[w] X,   D_v D_u H = Xᵀ F[w, w̃] X.
//! ```
//!
//! Along ψ the first designs move and the others stand still. With
//! `X_a = ∂X/∂ψ_a` and `z_a = X_a β` the chain rule is
//!
//! ```text
//! V_a      = g·z_a
//! s_a      = X_aᵀ g + Xᵀ H z_a
//! H_a      = sym(X_aᵀ H X) + Xᵀ T[z_a] X
//! V_ab     = g·z_ab + z_aᵀ H z_b
//! s_ab     = X_abᵀ g + X_aᵀ H z_b + X_bᵀ H z_a + Xᵀ (T[z_a] z_b + H z_ab)
//! H_ab     = sym(X_abᵀ H X + X_aᵀ H X_b + X_aᵀ T[z_b] X + X_bᵀ T[z_a] X)
//!            + Xᵀ (F[z_a, z_b] + T[z_ab]) X
//! D_u H_a  = sym(X_aᵀ T[w] X) + Xᵀ (F[z_a, w] + T[X_a u]) X
//! ```
//!
//! where `sym(A) = A + Aᵀ`.
//!
//! A monotone wiggle fits the same form. At one row its coefficients move the
//! index by a function of `q0`, and the Taylor coefficients of that function at
//! the row's own `q0` are channels with designs `B, B', B'', …`, which all read
//! the wiggle's coefficients.

use super::*;
use gam_linalg::faer_ndarray::fast_atb;
use ndarray::{CowArray, Ix2};
use std::borrow::Borrow;
use std::ops::Range;

/// One row's likelihood derivatives in its `K` channel values.
pub(crate) trait ChannelRow<const K: usize> {
    /// How many derivatives in `q0` channel `c` asks for before it counts: `d`
    /// for the wiggle's `d`th Taylor coefficient, `−1` for a channel that moves
    /// `q0` and so supplies one, else `0`. Entry `(c, d)` of a `k`th directional
    /// derivative of the Hessian vanishes when the two sum to more than `k`.
    const TAYLOR_ORDER: [i32; K];

    fn gradient_hessian(&self) -> ([f64; K], [[f64; K]; K]);
    fn third(&self, z: &[f64; K]) -> [[f64; K]; K];
    fn fourth(&self, z: &[f64; K], w: &[f64; K]) -> [[f64; K]; K];
}

/// The designs of the first channels and the coefficients each one reads. A
/// channel without a design stands still.
pub(crate) struct Channels<'a> {
    designs: Vec<&'a Array2<f64>>,
    ranges: Vec<Range<usize>>,
}

impl<'a> Channels<'a> {
    /// Each of `blocks` reads its own coefficients, all of `wiggle` the block
    /// after them.
    pub(crate) fn new(
        blocks: &[&'a Array2<f64>],
        wiggle: impl IntoIterator<Item = &'a Array2<f64>>,
    ) -> Self {
        let mut end = 0;
        let mut channels = Self {
            designs: Vec::new(),
            ranges: Vec::new(),
        };
        for &design in blocks {
            channels.designs.push(design);
            channels.ranges.push(end..end + design.ncols());
            end += design.ncols();
        }
        for design in wiggle {
            channels.designs.push(design);
            channels.ranges.push(end..end + design.ncols());
        }
        channels
    }

    fn coefficient_count(&self) -> usize {
        self.ranges.last().map_or(0, |range| range.end)
    }

    /// `X_c u` for every channel.
    fn along(&self, u: &Array1<f64>) -> Result<Vec<Array1<f64>>, String> {
        if u.len() != self.coefficient_count() {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "coefficient direction has {} entries, the channels read {}",
                    u.len(),
                    self.coefficient_count()
                ),
            }
            .into());
        }
        Ok(self
            .designs
            .iter()
            .zip(&self.ranges)
            .map(|(design, range)| fast_av(*design, &u.slice(s![range.clone()])))
            .collect())
    }
}

/// One row of channel values.
fn at<const K: usize>(values: &[impl Borrow<Array1<f64>>], row: usize) -> [f64; K] {
    std::array::from_fn(|c| {
        values.get(c).map_or(0.0, |values| {
            let values: &Array1<f64> = values.borrow();
            values[row]
        })
    })
}

/// The derivative of the first `M` designs along one ψ, and that derivative
/// applied to the current coefficients.
#[derive(Clone, Copy)]
pub(crate) struct Motion<'a, const M: usize> {
    pub(crate) designs: [CustomFamilyPsiLinearMapRef<'a>; M],
    pub(crate) values: [&'a Array1<f64>; M],
}

impl LocationScaleJointPsiDirection {
    pub(crate) fn motion(&self) -> Motion<'_, 2> {
        Motion {
            designs: [
                self.x_primary_psi.as_linear_map_ref(),
                self.x_ls_psi.as_linear_map_ref(),
            ],
            values: [&self.z_primary_psi, &self.z_ls_psi],
        }
    }
}

impl LocationScaleJointPsiSecondDrifts {
    pub(crate) fn motion(&self, x_primary: &Array2<f64>, x_ls: &Array2<f64>) -> Motion<'_, 2> {
        let map = |action, dense, design: &Array2<f64>| {
            second_psi_linear_map(action, dense, design.nrows(), design.ncols())
        };
        Motion {
            designs: [
                map(
                    self.x_primary_ab_action.as_ref(),
                    self.x_primary_ab.as_ref(),
                    x_primary,
                ),
                map(self.x_ls_ab_action.as_ref(), self.x_ls_ab.as_ref(), x_ls),
            ],
            values: [&self.z_primary_ab, &self.z_ls_ab],
        }
    }
}

/// What one row adds to the value, the score and the Hessian. Design factor 0
/// is `X`; factor `m + 1` is the design derivative of motion `m`.
struct RowTerms<const K: usize, const F: usize, const P: usize> {
    value: f64,
    score: [[f64; K]; F],
    /// Weights of the factor pairs named alongside the rows.
    curvature: [[[f64; K]; K]; P],
}

impl<const K: usize, const F: usize, const P: usize> RowTerms<K, F, P> {
    const ZERO: Self = Self {
        value: 0.0,
        score: [[0.0; K]; F],
        curvature: [[[0.0; K]; K]; P],
    };

    fn entries_mut(&mut self) -> impl Iterator<Item = &mut f64> {
        std::iter::once(&mut self.value)
            .chain(self.score.iter_mut().flatten())
            .chain(self.curvature.iter_mut().flatten().flatten())
    }
}

/// The pair `(X, X)`. Its weights are symmetric, every other pair is
/// symmetrized by the assembly.
const FIXED_PAIR: (usize, usize) = (0, 0);

/// No design moves along the coefficients.
const STILL: &[Motion<'_, 0>] = &[];

fn times<const K: usize>(matrix: &[[f64; K]; K], vector: &[f64; K]) -> [f64; K] {
    std::array::from_fn(|c| dot(&matrix[c], vector))
}

fn dot<const K: usize>(left: &[f64; K], right: &[f64; K]) -> f64 {
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}

fn plus<const K: usize>(left: [[f64; K]; K], right: [[f64; K]; K]) -> [[f64; K]; K] {
    std::array::from_fn(|c| std::array::from_fn(|d| left[c][d] + right[c][d]))
}

fn finite(row: usize, value: f64) -> Result<f64, GamlssError> {
    if value.is_finite() {
        return Ok(value);
    }
    Err(GamlssError::NumericalFailure {
        reason: format!("likelihood derivative of row {row} is not finite"),
    })
}

/// Evaluate `rows`, each multiplied by its sampling weight. A row outside the
/// sample is not evaluated.
fn weighted_rows<const K: usize, const F: usize, const P: usize>(
    rows: Range<usize>,
    weights: Option<&[f64]>,
    row_terms: &(impl Fn(usize) -> Result<RowTerms<K, F, P>, String> + Sync),
) -> Result<Vec<RowTerms<K, F, P>>, String> {
    rows.into_par_iter()
        .map(|row| {
            let weight = weights.map_or(1.0, |weights| weights[row]);
            if weight == 0.0 {
                return Ok(RowTerms::ZERO);
            }
            let mut terms = row_terms(row)?;
            for entry in terms.entries_mut() {
                *entry = finite(row, *entry * weight)?;
            }
            Ok(terms)
        })
        .collect()
}

fn sampling_weights(
    n: usize,
    subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
) -> Option<Vec<f64>> {
    subsample.map(|rows| {
        let mut weights = vec![0.0; n];
        for row in rows {
            weights[row.index] = row.weight;
        }
        weights
    })
}

/// Sum the rows into `(value, score, Hessian)`.
///
/// For every left factor the weighted right factors are added up row by row
/// before one matrix product is taken, and only half of the symmetric Hessian
/// is accumulated: the result is that half plus its transpose.
fn assemble<const K: usize, const F: usize, const P: usize, const M: usize>(
    channels: &Channels<'_>,
    motions: &[Motion<'_, M>],
    pairs: [(usize, usize); P],
    subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    row_terms: impl Fn(usize) -> Result<RowTerms<K, F, P>, String> + Sync,
) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
    let n = channels.designs[0].nrows();
    let total = channels.coefficient_count();
    let weights = sampling_weights(n, subsample);
    let chunk_rows = gam_runtime::resource::rows_for_target_bytes(
        gam_runtime::resource::ResourcePolicy::default_library().row_chunk_target_bytes,
        (F * total).max(1),
    );
    let mut value = 0.0;
    let mut score = Array1::<f64>::zeros(total);
    let mut half = Array2::<f64>::zeros((total, total));
    for start in (0..n).step_by(chunk_rows) {
        let rows = start..(start + chunk_rows).min(n);
        let terms = weighted_rows(rows.clone(), weights.as_deref(), &row_terms)?;
        value += terms.iter().map(|row| row.value).sum::<f64>();
        let mut factors: Vec<Vec<Option<CowArray<'_, f64, Ix2>>>> = Vec::with_capacity(F);
        factors.push(
            channels
                .designs
                .iter()
                .map(|design| Some(design.slice(s![rows.clone(), ..]).into()))
                .collect(),
        );
        for motion in motions {
            let mut moved: Vec<Option<CowArray<'_, f64, Ix2>>> =
                channels.designs.iter().map(|_| None).collect();
            for (slot, map) in moved.iter_mut().zip(&motion.designs) {
                *slot = match map {
                    CustomFamilyPsiLinearMapRef::Zero { .. } => None,
                    CustomFamilyPsiLinearMapRef::Dense(design) => {
                        Some(design.slice(s![rows.clone(), ..]).into())
                    }
                    CustomFamilyPsiLinearMapRef::First(_)
                    | CustomFamilyPsiLinearMapRef::Second(_) => Some(
                        map.row_chunk(rows.clone())
                            .map_err(|error| error.to_string())?
                            .into(),
                    ),
                };
            }
            factors.push(moved);
        }
        for (f, factor) in factors.iter().enumerate() {
            for (c, left) in factor.iter().enumerate() {
                let Some(left) = left else { continue };
                let range = channels.ranges[c].clone();
                let coefficients: Array1<f64> = terms.iter().map(|row| row.score[f][c]).collect();
                if coefficients.iter().any(|&coefficient| coefficient != 0.0) {
                    let mut score_c = score.slice_mut(s![range.clone()]);
                    score_c += &fast_atv(left, &coefficients);
                }

                if pairs.iter().all(|pair| pair.0 != f) {
                    continue;
                }
                // Only the fixed pair has `X` on the left, and of it only the
                // part from the diagonal block on.
                let first = if f == 0 { range.start } else { 0 };
                let mut right = Array2::<f64>::zeros((terms.len(), total - first));
                let used = right
                    .axis_iter_mut(Axis(0))
                    .into_par_iter()
                    .zip(&terms)
                    .enumerate()
                    .map(|(i, (mut out, row))| {
                        let mut used = false;
                        for (&pair, weights) in pairs.iter().zip(&row.curvature) {
                            if pair.0 != f {
                                continue;
                            }
                            for (d, design) in factors[pair.1].iter().enumerate() {
                                let Some(design) = design else { continue };
                                let weight = match (pair == FIXED_PAIR, d.cmp(&c)) {
                                    (true, std::cmp::Ordering::Less) => 0.0,
                                    (true, std::cmp::Ordering::Equal) => 0.5 * weights[c][d],
                                    _ => weights[c][d],
                                };
                                if weight != 0.0 {
                                    let columns = &channels.ranges[d];
                                    out.slice_mut(s![columns.start - first..columns.end - first])
                                        .scaled_add(weight, &design.row(i));
                                    used = true;
                                }
                            }
                        }
                        used
                    })
                    .reduce(|| false, |a, b| a | b);
                if used {
                    let mut half_c = half.slice_mut(s![range, first..]);
                    half_c += &fast_atb(left, &right);
                }
            }
        }
    }
    let hessian = &half + &half.t();
    Ok((value, score, hessian))
}

/// `s`.
pub(crate) fn gradient<const K: usize, R: ChannelRow<K>>(
    channels: &Channels<'_>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<Array1<f64>, String> {
    let (_, gradient, _) = assemble(channels, STILL, [], None, |i| {
        Ok(RowTerms::<K, 1, 0> {
            score: [row(i)?.gradient_hessian().0],
            ..RowTerms::ZERO
        })
    })?;
    Ok(gradient)
}

/// `s` and `H`.
pub(crate) fn gradient_hessian<const K: usize, R: ChannelRow<K>>(
    channels: &Channels<'_>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<(Array1<f64>, Array2<f64>), String> {
    let (_, gradient, hessian) = assemble(channels, STILL, [FIXED_PAIR], None, |i| {
        let (gradient, hessian) = row(i)?.gradient_hessian();
        Ok(RowTerms::<K, 1, 1> {
            value: 0.0,
            score: [gradient],
            curvature: [hessian],
        })
    })?;
    Ok((gradient, hessian))
}

/// `Xᵀ M X` for symmetric row weights `M`.
fn congruence<const K: usize>(
    channels: &Channels<'_>,
    weights: impl Fn(usize) -> Result<[[f64; K]; K], String> + Sync,
) -> Result<Array2<f64>, String> {
    let (_, _, matrix) = assemble(channels, STILL, [FIXED_PAIR], None, |i| {
        Ok(RowTerms::<K, 1, 1> {
            curvature: [weights(i)?],
            ..RowTerms::ZERO
        })
    })?;
    Ok(matrix)
}

/// `D_u H`.
pub(crate) fn hessian_along<const K: usize, R: ChannelRow<K>>(
    channels: &Channels<'_>,
    u: &Array1<f64>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<Array2<f64>, String> {
    let w = channels.along(u)?;
    congruence(channels, |i| Ok(row(i)?.third(&at(&w, i))))
}

/// `D_v D_u H`.
pub(crate) fn hessian_along_both<const K: usize, R: ChannelRow<K>>(
    channels: &Channels<'_>,
    u: &Array1<f64>,
    v: &Array1<f64>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<Array2<f64>, String> {
    let (along_u, along_v) = (channels.along(u)?, channels.along(v)?);
    congruence(channels, |i| {
        Ok(row(i)?.fourth(&at(&along_u, i), &at(&along_v, i)))
    })
}

/// `V_a`, `s_a` and `H_a`. A design that moves through an implicit operator
/// gets `H_a` as an operator too, so its derivative is never formed as a matrix.
pub(crate) fn first_order<const K: usize, const M: usize, R: ChannelRow<K>>(
    channels: &Channels<'_>,
    a: Motion<'_, M>,
    subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<gam_problem::ExactNewtonJointPsiTerms, String> {
    const PAIRS: [(usize, usize); 2] = [FIXED_PAIR, (1, 0)];
    let row_terms = |i: usize| {
        let row = row(i)?;
        let (gradient, hessian) = row.gradient_hessian();
        let z = at(&a.values, i);
        Ok(RowTerms::<K, 2, 2> {
            value: dot(&gradient, &z),
            score: [times(&hessian, &z), gradient],
            curvature: [row.third(&z), hessian],
        })
    };
    let implicit = a
        .designs
        .iter()
        .any(|map| matches!(map, CustomFamilyPsiLinearMapRef::First(_)));
    if !implicit {
        let (objective_psi, score_psi, hessian_psi) =
            assemble(channels, &[a], PAIRS, subsample, row_terms)?;
        return Ok(gam_problem::ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi,
            hessian_psi_operator: None,
        });
    }

    let n = channels.designs[0].nrows();
    let total = channels.coefficient_count();
    let terms = weighted_rows(0..n, sampling_weights(n, subsample).as_deref(), &row_terms)?;
    let column = |entry: &dyn Fn(&RowTerms<K, 2, 2>) -> f64| -> Array1<f64> {
        terms.iter().map(entry).collect()
    };
    let mut score_psi = Array1::<f64>::zeros(total);
    let mut operator_channels = Vec::with_capacity(K);
    let mut contributions = Vec::new();
    for c in 0..channels.designs.len() {
        let range = channels.ranges[c].clone();
        let mut score_c = score_psi.slice_mut(s![range.clone()]);
        score_c += &fast_atv(channels.designs[c], &column(&|row| row.score[0][c]));
        let action = match a.designs.get(c) {
            Some(map) => {
                score_c += &map.transpose_mul(column(&|row| row.score[1][c]).view());
                match map {
                    CustomFamilyPsiLinearMapRef::First(action) => Some((*action).clone()),
                    CustomFamilyPsiLinearMapRef::Zero { .. } => None,
                    CustomFamilyPsiLinearMapRef::Dense(_)
                    | CustomFamilyPsiLinearMapRef::Second(_) => {
                        return Err(GamlssError::UnsupportedConfiguration {
                            reason: "one ψ moves an implicit and a dense design".to_string(),
                        }
                        .into());
                    }
                }
            }
            None => None,
        };
        operator_channels.push(CustomFamilyJointDesignChannel::new(
            range,
            shared_dense_arc(channels.designs[c]),
            action,
        ));
        for d in 0..channels.designs.len() {
            let drift = column(&|row| row.curvature[0][c][d]);
            let fixed = column(&|row| row.curvature[1][c][d]);
            if drift.iter().chain(&fixed).any(|&weight| weight != 0.0) {
                contributions.push(CustomFamilyJointDesignPairContribution::new(
                    c, d, fixed, drift,
                ));
            }
        }
    }
    Ok(gam_problem::ExactNewtonJointPsiTerms {
        objective_psi: terms.iter().map(|row| row.value).sum(),
        score_psi,
        hessian_psi: Array2::zeros((0, 0)),
        hessian_psi_operator: Some(Arc::new(CustomFamilyJointPsiOperator::new(
            total,
            operator_channels,
            contributions,
        ))),
    })
}

/// `V_ab`, `s_ab` and `H_ab`.
pub(crate) fn second_order<const K: usize, const M: usize, R: ChannelRow<K>>(
    channels: &Channels<'_>,
    a: Motion<'_, M>,
    b: Motion<'_, M>,
    ab: Motion<'_, M>,
    subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<ExactNewtonJointPsiSecondOrderTerms, String> {
    const PAIRS: [(usize, usize); 5] = [FIXED_PAIR, (1, 0), (2, 0), (1, 2), (3, 0)];
    let (objective_psi_psi, score_psi_psi, hessian_psi_psi) =
        assemble(channels, &[a, b, ab], PAIRS, subsample, |i| {
            let row = row(i)?;
            let (gradient, hessian) = row.gradient_hessian();
            let [z_a, z_b, z_ab] = [a, b, ab].map(|motion| at(&motion.values, i));
            let third_a = row.third(&z_a);
            let third_b = row.third(&z_b);
            let hessian_b = times(&hessian, &z_b);
            let along_both = times(&third_a, &z_b);
            let hessian_ab = times(&hessian, &z_ab);
            Ok(RowTerms::<K, 4, 5> {
                value: dot(&gradient, &z_ab) + dot(&z_a, &hessian_b),
                score: [
                    std::array::from_fn(|c| along_both[c] + hessian_ab[c]),
                    hessian_b,
                    times(&hessian, &z_a),
                    gradient,
                ],
                curvature: [
                    plus(row.fourth(&z_a, &z_b), row.third(&z_ab)),
                    third_b,
                    third_a,
                    hessian,
                    hessian,
                ],
            })
        })?;
    Ok(ExactNewtonJointPsiSecondOrderTerms {
        objective_psi_psi,
        score_psi_psi,
        hessian_psi_psi,
        hessian_psi_psi_operator: None,
    })
}

/// `D_u H_a`, the change of `H_a` as the coefficients move along `u`.
pub(crate) fn hessian_drift<const K: usize, const M: usize, R: ChannelRow<K>>(
    channels: &Channels<'_>,
    a: Motion<'_, M>,
    u: &Array1<f64>,
    subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<Array2<f64>, String> {
    let w = channels.along(u)?;
    let moved: [Array1<f64>; M] =
        std::array::from_fn(|c| a.designs[c].forward_mul(u.slice(s![channels.ranges[c].clone()])));
    let (_, _, hessian) = assemble(channels, &[a], [FIXED_PAIR, (1, 0)], subsample, |i| {
        let row = row(i)?;
        let w_i = at(&w, i);
        Ok(RowTerms::<K, 2, 2> {
            value: 0.0,
            score: [[0.0; K]; 2],
            curvature: [
                plus(row.fourth(&at(&a.values, i), &w_i), row.third(&at(&moved, i))),
                row.third(&w_i),
            ],
        })
    })?;
    Ok(hessian)
}

/// The channels with designs that operators can keep: the same three matrices
/// without forming them. All operators of one workspace share the designs'
/// identities, so they share one pair-gram table per projection factor (#2940).
pub(crate) struct SharedChannels {
    blocks: Vec<SharedDesign>,
    wiggle: Vec<SharedDesign>,
}

impl SharedChannels {
    pub(crate) fn new(blocks: Vec<SharedDesign>, wiggle: Vec<Array2<f64>>) -> Self {
        Self {
            blocks,
            wiggle: wiggle.into_iter().map(SharedDesign::new).collect(),
        }
    }

    fn channels(&self) -> Channels<'_> {
        let blocks: Vec<&Array2<f64>> = self
            .blocks
            .iter()
            .map(|design| design.matrix().as_ref())
            .collect();
        Channels::new(&blocks, self.wiggle.iter().map(|design| design.matrix().as_ref()))
    }

    /// `Xᵀ M X`, where `M` is a derivative of the Hessian of rows `R` along
    /// `directions` directions.
    fn congruence<const K: usize, R: ChannelRow<K>>(
        &self,
        directions: i32,
        row_factor: Option<&Array1<f64>>,
        weights: impl Fn(usize) -> Result<[[f64; K]; K], String> + Sync,
    ) -> Result<RowCoeffOperator, String> {
        let mut channels: Vec<(usize, SharedDesign)> = self.blocks.iter().cloned().enumerate().collect();
        channels.extend(self.wiggle.iter().map(|design| (self.blocks.len(), design.clone())));
        let count = channels.len();
        let pairs: Vec<(usize, usize)> = (0..count)
            .flat_map(|c| (c..count).map(move |d| (c, d)))
            .filter(|&(c, d)| R::TAYLOR_ORDER[c] + R::TAYLOR_ORDER[d] <= directions)
            .collect();
        channels.truncate(pairs.iter().map(|&(_, d)| d + 1).max().unwrap_or(0));
        let widths = self.blocks.iter().chain(self.wiggle.first());
        let widths = widths.map(|design| design.matrix().ncols()).collect();
        let n = self.blocks[0].matrix().nrows();
        let mut coefficients = Array2::<f64>::zeros((n, pairs.len()));
        coefficients
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .try_for_each(|(i, mut out)| {
                let weights = weights(i)?;
                for (slot, &(c, d)) in out.iter_mut().zip(&pairs) {
                    *slot = finite(i, weights[c][d])?;
                }
                Ok::<_, String>(())
            })?;
        let coefficients = coefficients.columns().into_iter().map(|c| c.to_owned());
        let pairs = pairs.into_iter().zip(coefficients);
        Ok(RowCoeffOperator::from_directions(
            widths,
            channels,
            pairs.map(|((c, d), weights)| (c, d, weights)).collect(),
            n,
        )
        .with_row_factor(row_factor))
    }

    /// `H`.
    pub(crate) fn hessian<const K: usize, R: ChannelRow<K>>(
        &self,
        row_factor: Option<&Array1<f64>>,
        row: impl Fn(usize) -> Result<R, String> + Sync,
    ) -> Result<RowCoeffOperator, String> {
        self.congruence::<K, R>(0, row_factor, |i| Ok(row(i)?.gradient_hessian().1))
    }

    /// `D_u H`.
    pub(crate) fn hessian_along<const K: usize, R: ChannelRow<K>>(
        &self,
        u: &Array1<f64>,
        row_factor: Option<&Array1<f64>>,
        row: impl Fn(usize) -> Result<R, String> + Sync,
    ) -> Result<RowCoeffOperator, String> {
        let w = self.channels().along(u)?;
        self.congruence::<K, R>(1, row_factor, |i| Ok(row(i)?.third(&at(&w, i))))
    }

    /// `D_v D_u H`.
    pub(crate) fn hessian_along_both<const K: usize, R: ChannelRow<K>>(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
        row_factor: Option<&Array1<f64>>,
        row: impl Fn(usize) -> Result<R, String> + Sync,
    ) -> Result<RowCoeffOperator, String> {
        let (along_u, along_v) = (self.channels().along(u)?, self.channels().along(v)?);
        self.congruence::<K, R>(2, row_factor, |i| {
            Ok(row(i)?.fourth(&at(&along_u, i), &at(&along_v, i)))
        })
    }
}
