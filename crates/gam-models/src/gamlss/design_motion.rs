//! Likelihood derivatives when the designs themselves move with ψ.
//!
//! Row `i` enters a location-scale likelihood through `K` channels
//! `η_c = X_c[i]·β_c`. Along ψ the first two designs move and any others stand
//! still. With `g`, `H`, `T[·]`, `F[·,·]` the row's gradient, Hessian and
//! contracted third and fourth derivatives in its channels, `X_a = ∂X/∂ψ_a`,
//! `z_a = X_a β` and `w = X u`, the chain rule is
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
//! where `sym(A) = A + Aᵀ`. A family supplies only its row derivatives.
//!
//! A monotone wiggle fits the same form. At one row its coefficients move the
//! index by a function of `q0`, and the Taylor coefficients of that function at
//! the row's own `q0` are channels with designs `B, B', B'', …` that ψ leaves
//! alone.

use super::*;
use gam_linalg::faer_ndarray::fast_atb;
use ndarray::{CowArray, Ix2};
use std::ops::Range;

/// One row's likelihood derivatives in its `K` channel values.
pub(crate) trait ChannelRow<const K: usize> {
    fn gradient_hessian(&self) -> ([f64; K], [[f64; K]; K]);
    fn third(&self, z: &[f64; K]) -> [[f64; K]; K];
    fn fourth(&self, z: &[f64; K], w: &[f64; K]) -> [[f64; K]; K];
}

/// The designs of the channels and the coefficients each one reads.
pub(crate) struct Channels<'a, const K: usize> {
    pub(crate) designs: [&'a Array2<f64>; K],
    pub(crate) ranges: [Range<usize>; K],
}

impl<const K: usize> Channels<'_, K> {
    fn coefficient_count(&self) -> usize {
        self.ranges.iter().map(|range| range.end).max().unwrap_or(0)
    }
}

/// The derivative of the two moving designs along one ψ, and that derivative
/// applied to the current coefficients.
#[derive(Clone, Copy)]
pub(crate) struct Motion<'a> {
    pub(crate) designs: [CustomFamilyPsiLinearMapRef<'a>; 2],
    pub(crate) values: [&'a Array1<f64>; 2],
}

impl Motion<'_> {
    fn at<const K: usize>(&self, row: usize) -> [f64; K] {
        std::array::from_fn(|c| self.values.get(c).map_or(0.0, |values| values[row]))
    }
}

impl LocationScaleJointPsiDirection {
    pub(crate) fn motion(&self) -> Motion<'_> {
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
    pub(crate) fn motion(&self, x_primary: &Array2<f64>, x_ls: &Array2<f64>) -> Motion<'_> {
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

fn times<const K: usize>(matrix: &[[f64; K]; K], vector: &[f64; K]) -> [f64; K] {
    std::array::from_fn(|c| dot(&matrix[c], vector))
}

fn dot<const K: usize>(left: &[f64; K], right: &[f64; K]) -> f64 {
    left.iter().zip(right).map(|(l, r)| l * r).sum()
}

fn plus<const K: usize>(left: [[f64; K]; K], right: [[f64; K]; K]) -> [[f64; K]; K] {
    std::array::from_fn(|c| std::array::from_fn(|d| left[c][d] + right[c][d]))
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
                *entry *= weight;
                if !entry.is_finite() {
                    return Err(GamlssError::NumericalFailure {
                        reason: format!("design-motion derivative of row {row} is not finite"),
                    }
                    .into());
                }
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
fn assemble<const K: usize, const F: usize, const P: usize>(
    channels: &Channels<'_, K>,
    motions: &[Motion<'_>],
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
        let mut factors: Vec<[Option<CowArray<'_, f64, Ix2>>; K]> = Vec::with_capacity(F);
        factors.push(std::array::from_fn(|c| {
            Some(channels.designs[c].slice(s![rows.clone(), ..]).into())
        }));
        for motion in motions {
            let mut moved: [Option<CowArray<'_, f64, Ix2>>; K] = std::array::from_fn(|_| None);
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

                let mut right = Array2::<f64>::zeros((terms.len(), total));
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
                                    out.slice_mut(s![channels.ranges[d].clone()])
                                        .scaled_add(weight, &design.row(i));
                                    used = true;
                                }
                            }
                        }
                        used
                    })
                    .reduce(|| false, |a, b| a | b);
                if used {
                    let mut half_c = half.slice_mut(s![range, ..]);
                    half_c += &fast_atb(left, &right);
                }
            }
        }
    }
    let hessian = &half + &half.t();
    Ok((value, score, hessian))
}

/// `V_a`, `s_a` and `H_a`. A design that moves through an implicit operator
/// gets `H_a` as an operator too, so its derivative is never formed as a matrix.
pub(crate) fn first_order<const K: usize, R: ChannelRow<K>>(
    channels: &Channels<'_, K>,
    a: Motion<'_>,
    subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<gam_problem::ExactNewtonJointPsiTerms, String> {
    const PAIRS: [(usize, usize); 2] = [FIXED_PAIR, (1, 0)];
    let row_terms = |i: usize| {
        let row = row(i)?;
        let (gradient, hessian) = row.gradient_hessian();
        let z = a.at(i);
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
    let mut contributions = Vec::with_capacity(K * K);
    for c in 0..K {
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
        for d in 0..K {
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
pub(crate) fn second_order<const K: usize, R: ChannelRow<K>>(
    channels: &Channels<'_, K>,
    a: Motion<'_>,
    b: Motion<'_>,
    ab: Motion<'_>,
    subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<ExactNewtonJointPsiSecondOrderTerms, String> {
    const PAIRS: [(usize, usize); 5] = [FIXED_PAIR, (1, 0), (2, 0), (1, 2), (3, 0)];
    let (objective_psi_psi, score_psi_psi, hessian_psi_psi) =
        assemble(channels, &[a, b, ab], PAIRS, subsample, |i| {
            let row = row(i)?;
            let (gradient, hessian) = row.gradient_hessian();
            let [z_a, z_b, z_ab] = [a, b, ab].map(|motion| motion.at(i));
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
pub(crate) fn hessian_drift<const K: usize, R: ChannelRow<K>>(
    channels: &Channels<'_, K>,
    a: Motion<'_>,
    u: &Array1<f64>,
    subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    row: impl Fn(usize) -> Result<R, String> + Sync,
) -> Result<Array2<f64>, String> {
    if u.len() != channels.coefficient_count() {
        return Err(GamlssError::DimensionMismatch {
            reason: format!(
                "coefficient direction has {} entries, the channels read {}",
                u.len(),
                channels.coefficient_count()
            ),
        }
        .into());
    }
    let part = |c: usize| u.slice(s![channels.ranges[c].clone()]);
    let w: [Array1<f64>; K] = std::array::from_fn(|c| fast_av(channels.designs[c], &part(c)));
    let moved: [Array1<f64>; 2] = std::array::from_fn(|c| a.designs[c].forward_mul(part(c)));
    let moved = Motion {
        designs: a.designs,
        values: [&moved[0], &moved[1]],
    };
    let (_, _, hessian) = assemble(channels, &[a], [FIXED_PAIR, (1, 0)], subsample, |i| {
        let row = row(i)?;
        let w_i: [f64; K] = std::array::from_fn(|c| w[c][i]);
        Ok(RowTerms::<K, 2, 2> {
            value: 0.0,
            score: [[0.0; K]; 2],
            curvature: [
                plus(row.fourth(&a.at(i), &w_i), row.third(&moved.at(i))),
                row.third(&w_i),
            ],
        })
    })?;
    Ok(hessian)
}
