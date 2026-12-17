//! The outer gradient and Hessian of the constrained Laplace term (gam#2765).
//!
//! The term is `L − ½ln|Λ|` ([`ConeNormalizerTerm`]). The criterion's own log-determinant is taken
//! on `Λ`, so its traces price `½tr(Λ⁻¹Λ̇)` and `½tr(Λ⁻¹Λ̈) − ½tr(Λ⁻¹Λ̇Λ⁻¹Λ̇)` at fixed sites, and
//! [`ConeLaplace`](crate::constrained_posterior::ConeLaplace) returns the rest from the motion of
//! the mode, of the KKT gradient and of the precision.
//!
//! A profiled Gaussian scale moves the term as well (gam#3234): the posterior it truncates has
//! precision `M/φ̂` and KKT gradient `g/φ̂`, so with `ℓ = φ̂̇/φ̂`
//!
//! ```text
//!   d(M/φ̂)  = Ṁ/φ̂ − ℓ(M/φ̂)
//!   d²(M/φ̂) = [M̈ − ℓⱼṀᵢ − ℓᵢṀⱼ]/φ̂ − (ℓᵢⱼ − ℓᵢℓⱼ)(M/φ̂),    ℓᵢⱼ = ∂ℓᵢ/∂θⱼ
//! ```
//!
//! and the same for `g`. The criterion's traces take `Λ` in the unscaled units and miss the scale's
//! motion, which is added here.
//!
//! The criterion's operator, its drifts and its scores carry the factor `s`
//! ([`InnerSolution::rho_curvature_scale`]). The term is priced without it, so each is divided by it.

use super::*;
use crate::constrained_posterior::{
    ConeLaplaceFirstOrder, ConeLaplaceMotion, ConeLaplacePairMotion, ConeLaplaceRefusal,
};

/// One coordinate's motion of the term, which its pairs read again.
struct ConeCoordinate {
    order: ConeLaplaceFirstOrder,
    /// `ℓ`, zero at a fixed scale.
    scale_rate: f64,
    /// `Ṁ` on the term's pair loads and `ġ`, before the profiled scale divides them.
    precision_rate_on_loads: Array2<f64>,
    gradient_rate: Array1<f64>,
}

/// The term's gradient, and what its Hessian reads again.
pub(crate) struct ConeDerivatives<'a> {
    first: &'a OuterFirstOrder<'a>,
    term: &'a ConeNormalizerTerm,
    /// The vectors a pair's second precision drift is read on, `δ̄` first.
    loads: Vec<Array1<f64>>,
    coordinates: Vec<ConeCoordinate>,
    pub(crate) gradient: Array1<f64>,
}

/// A pair of coordinates whose fixed-β second derivatives are known, with the right-hand side
/// `Mβ̈ = rhs` of a free mode and the second mode response `β̈`.
struct ConePair {
    i: usize,
    j: usize,
    fixed_beta: Option<HyperCoordPair>,
    rhs: Array1<f64>,
    second_response: Array1<f64>,
}

fn row_motion_refusal(reason: String) -> RemlLamlError {
    RemlLamlError::ConeNormalizer(ConeLaplaceRefusal::RowMotion { reason })
}

impl<'a> ConeDerivatives<'a> {
    pub(crate) fn new(
        first: &'a OuterFirstOrder<'a>,
        term: &'a ConeNormalizerTerm,
    ) -> Result<Self, RemlLamlError> {
        let total = first.scores.len();
        let loads = term.laplace.pair_loads();
        let mut cone = Self {
            first,
            term,
            loads: loads.columns().into_iter().map(|load| load.to_owned()).collect(),
            coordinates: Vec::new(),
            gradient: Array1::zeros(total),
        };
        for idx in 0..total {
            let (coordinate, rate) = cone.coordinate(idx)?;
            cone.coordinates.push(coordinate);
            cone.gradient[idx] = rate;
        }
        Ok(cone)
    }

    /// The scale the term is priced on, where the criterion profiles it.
    fn profiled(&self) -> Option<(&'a ProfiledConeScale, &'a ProfiledGaussianScale)> {
        self.term.profiled.as_ref().zip(self.first.profiled)
    }

    /// `ġ = Mβ̇ + ∂∇F|_β` in the term's units, zero while the mode is free.
    fn gradient_rate(&self, mode_rate: &Array1<f64>, fixed_beta: Array1<f64>) -> Array1<f64> {
        let Some(face) = &self.term.face else { return Array1::zeros(mode_rate.len()) };
        (face.stationarity.dot(mode_rate) + fixed_beta) / self.first.solution.rho_curvature_scale
    }

    /// `apply` on every pair load, one column each.
    fn on_loads(&self, apply: impl Fn(&Array1<f64>) -> Array1<f64>) -> Array2<f64> {
        let mut image = Array2::<f64>::zeros((self.loads[0].len(), self.loads.len()));
        for (mut column, load) in image.columns_mut().into_iter().zip(&self.loads) {
            column.assign(&apply(load));
        }
        image
    }

    fn coordinate(&self, idx: usize) -> Result<(ConeCoordinate, f64), RemlLamlError> {
        let first = self.first;
        let laplace = &self.term.laplace;
        let units = first.solution.rho_curvature_scale;
        let drift = first.drift(idx);
        let mode_response = -&first.mode_responses[idx];
        let gradient_rate = self.gradient_rate(&mode_response, first.operator_score(idx));
        let precision_rate_on_loads = self.on_loads(|load| drift.apply(load) / units);
        let mut precision_rate_on_normals = Array2::<f64>::zeros(laplace.normal_solves().raw_dim());
        for (mut image, normal) in precision_rate_on_normals
            .columns_mut()
            .into_iter()
            .zip(laplace.normal_solves().columns())
        {
            image.assign(&(drift.apply(&normal.to_owned()) / units));
        }
        // Only a ψ coordinate can move the design the inequality rows are built on (gam#3171).
        let constraint_rate = match (
            idx.checked_sub(first.lambdas.len()),
            self.term.input.constraint_motion.as_ref(),
        ) {
            (Some(ext), Some(source)) => source.first(ext).map_err(row_motion_refusal)?,
            _ => None,
        };
        let mut motion = ConeLaplaceMotion {
            mode_response,
            gradient_rate: gradient_rate.clone(),
            precision_rate_on_mean: precision_rate_on_loads.column(0).to_owned(),
            precision_rate_on_normals,
            constraint_rate,
        };
        let (mut scale_rate, mut scale_share) = (0.0, 0.0);
        if let Some((state, profile)) = self.profiled() {
            // `φ̂ = D/ν`, and the penalized deviance `D` moves by twice the fixed-β cost rate.
            scale_rate = 2.0 * first.data_fit_rate(idx) / profile.residual_dof;
            motion.gradient_rate =
                motion.gradient_rate / profile.scale - &state.gradient * scale_rate;
            motion.precision_rate_on_mean = motion.precision_rate_on_mean / profile.scale
                - &state.precision_on_loads.column(0) * scale_rate;
            motion.precision_rate_on_normals = motion.precision_rate_on_normals / profile.scale
                - &state.precision_on_normals * scale_rate;
            scale_share = 0.5 * scale_rate * state.trace_deficit;
        }
        let order = laplace.first_order(&motion).map_err(RemlLamlError::ConeNormalizer)?;
        let rate = order.derivative + scale_share;
        Ok((ConeCoordinate { order, scale_rate, precision_rate_on_loads, gradient_rate }, rate))
    }

    /// The term's exact outer Hessian.
    ///
    /// `M̈ᵢⱼ = ∂²M|_β + D_β(∂M)[β̇] + D²_βM[β̇ᵢ, β̇ⱼ] + D_βM[β̈ᵢⱼ]` is read only on the term's pair
    /// loads: the mean offset `δ̄`, and one more for every normal the lift acts on.
    pub(crate) fn hessian(&self) -> Result<Array2<f64>, RemlLamlError> {
        let first = self.first;
        let total = first.scores.len();
        let pairs = self.pairs()?;
        let deriv = &*first.solution.deriv_provider;
        let response_shares: Vec<Vec<Option<Array1<f64>>>> = if deriv.has_corrections() {
            let triples: Vec<_> = pairs
                .iter()
                .map(|pair| {
                    let (v_i, v_j) = (&first.mode_responses[pair.i], &first.mode_responses[pair.j]);
                    (v_i.clone(), v_j.clone(), pair.second_response.clone())
                })
                .collect();
            self.loads
                .iter()
                .map(|load| deriv.hessian_second_derivative_corrections_applied(&triples, load))
                .collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        let second_drifts: Vec<Array2<f64>> = pairs
            .par_iter()
            .map(|pair| gam_problem::with_nested_parallel(|| self.second_drift_on_loads(pair)))
            .collect::<Result<_, String>>()?;
        // `tr(Λ̃⁻¹Ṁ(I − B))` of every coordinate and `tr(B(I − B))`, `B = Λ̃⁻¹M`.
        let scale_traces = self.profiled().map(|(state, profile)| {
            let fraction = &state.precision_fraction;
            let complement = Array2::<f64>::eye(fraction.nrows()) - fraction;
            let weight = complement.dot(&state.laplace_precision_inverse);
            let units = first.solution.rho_curvature_scale * profile.scale;
            let deficits: Vec<f64> = (0..total)
                .map(|idx| {
                    let columns = weight.columns().into_iter().enumerate();
                    let trace: f64 = columns
                        .map(|(row, column)| first.drift(idx).apply(&column.to_owned())[row])
                        .sum();
                    trace / units
                })
                .collect();
            let curvature = fraction.diag().sum() - dense::trace_product(fraction, fraction);
            (deficits, curvature)
        });

        let mut hessian = Array2::<f64>::zeros((total, total));
        for (index, (pair, mut precision_rate_on_loads)) in
            pairs.iter().zip(second_drifts).enumerate()
        {
            let (i, j) = (pair.i, pair.j);
            for (mut column, shares) in
                precision_rate_on_loads.columns_mut().into_iter().zip(&response_shares)
            {
                if let Some(share) = &shares[index] {
                    column += share;
                }
            }
            precision_rate_on_loads /= first.solution.rho_curvature_scale;
            let mut gradient_rate = self.gradient_rate(&pair.second_response, -&pair.rhs);
            let mut scale_share = 0.0;
            if let (Some((state, profile)), Some((deficits, curvature))) =
                (self.profiled(), scale_traces.as_ref())
            {
                let (a, b) = (&self.coordinates[i], &self.coordinates[j]);
                let (rate_i, rate_j) = (a.scale_rate, b.scale_rate);
                let second_rate = 2.0 * self.data_fit_second_rate(pair, profile)?
                    / profile.residual_dof;
                let shift = second_rate - rate_i * rate_j;
                precision_rate_on_loads = (precision_rate_on_loads
                    - &a.precision_rate_on_loads * rate_j
                    - &b.precision_rate_on_loads * rate_i)
                    / profile.scale
                    - &state.precision_on_loads * shift;
                gradient_rate =
                    (gradient_rate - &a.gradient_rate * rate_j - &b.gradient_rate * rate_i)
                        / profile.scale
                        - &state.gradient * shift;
                scale_share = 0.5
                    * (rate_i * rate_j * curvature + second_rate * state.trace_deficit
                        - rate_j * deficits[i]
                        - rate_i * deficits[j]);
            }
            let k = first.lambdas.len();
            let constraint_rate = match (
                i.checked_sub(k),
                j.checked_sub(k),
                self.term.input.constraint_motion.as_ref(),
            ) {
                (Some(ext_i), Some(ext_j), Some(source)) => {
                    source.second(ext_i, ext_j).map_err(row_motion_refusal)?
                }
                _ => None,
            };
            let motion = ConeLaplacePairMotion {
                mode_response: pair.second_response.clone(),
                gradient_rate,
                precision_rate_on_loads,
                constraint_rate,
            };
            let (order_i, order_j) = (&self.coordinates[i].order, &self.coordinates[j].order);
            let second = self.term.laplace.second_order(order_i, order_j, &motion);
            let value = second.map_err(RemlLamlError::ConeNormalizer)? + scale_share;
            hessian[[i, j]] = value;
            hessian[[j, i]] = value;
        }
        Ok(hessian)
    }

    /// Every pair `i ≤ j`, with the fixed-β object the family supplies for all but the `ρρ` ones.
    fn pairs(&self) -> Result<Vec<ConePair>, String> {
        let first = self.first;
        let solution = first.solution;
        let k = first.lambdas.len();
        let total = first.scores.len();
        let rhs_correction = solution.deriv_provider.mode_response_rhs_correction();
        let indices: Vec<(usize, usize)> =
            (0..total).flat_map(|i| (i..total).map(move |j| (i, j))).collect();
        // A family's pair is a pass over the rows. The solution keeps it, so the criterion's own
        // Hessian reads the same object.
        let fixed_beta: Vec<Option<HyperCoordPair>> = indices
            .par_iter()
            .map(|&(i, j)| {
                let Some(ext_j) = j.checked_sub(k) else { return Ok(None) };
                let (pair_fn, moving) = match i.checked_sub(k) {
                    None => (solution.rho_ext_pair_fn.as_ref(), i),
                    Some(ext_i) => (solution.ext_coord_pair_fn.as_ref(), ext_i),
                };
                let pair_fn = pair_fn.ok_or_else(|| assembly::missing_pairs(solution))?;
                gam_problem::with_nested_parallel(|| pair_fn(moving, ext_j)).map(Some)
            })
            .collect::<Result<_, String>>()?;
        let right_hand_sides = indices
            .iter()
            .zip(&fixed_beta)
            .map(|(&(i, j), fixed_beta)| {
                let (v_i, v_j) = (&first.mode_responses[i], &first.mode_responses[j]);
                let (ext_i, ext_j) = (i.checked_sub(k), j.checked_sub(k));
                let mut rhs = first.drift(j).apply(v_i);
                match ext_i {
                    None => {
                        let lambda = first.curvature_lambdas[i];
                        rhs += &solution.penalty_coords[i].scaled_matvec(v_j, lambda);
                    }
                    Some(ext) => {
                        solution.ext_coords[ext].drift.scaled_add_apply(v_j.view(), 1.0, &mut rhs);
                    }
                }
                match fixed_beta {
                    Some(pair) => rhs -= &pair.g,
                    None if i == j => rhs -= &first.operator_score(i),
                    None => {}
                }
                if let Some(correction) = &rhs_correction {
                    rhs += &correction(ext_i, ext_j, v_i, v_j)?;
                }
                Ok(rhs)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let second_responses = first.second_responses(&indices, &right_hand_sides)?;
        Ok(indices
            .into_iter()
            .zip(fixed_beta)
            .zip(right_hand_sides.into_iter().zip(second_responses))
            .map(|(((i, j), fixed_beta), (rhs, second_response))| ConePair {
                i,
                j,
                fixed_beta,
                rhs,
                second_response,
            })
            .collect())
    }

    /// `∂²M|_β + D_β(∂ᵢM)[β̇ⱼ] + D_β(∂ⱼM)[β̇ᵢ]` on the pair loads.
    fn second_drift_on_loads(&self, pair: &ConePair) -> Result<Array2<f64>, String> {
        let mut image = self.on_loads(|load| match &pair.fixed_beta {
            Some(fixed_beta) => match &fixed_beta.b_operator {
                Some(operator) => operator.mul_vec(load),
                None => fixed_beta.b_mat.dot(load),
            },
            None if pair.i == pair.j => self.first.solution.penalty_coords[pair.i]
                .scaled_matvec(load, self.first.curvature_lambdas[pair.i]),
            None => Array1::zeros(load.len()),
        });
        self.first.visit_moving_drifts(pair.i, pair.j, |count, drift| {
            image.scaled_add(count, &self.on_loads(|load| drift.apply(load)));
        })?;
        Ok(image)
    }

    /// The pair's entry of the criterion's data-fit Hessian, which is `½νℓᵢⱼ`.
    fn data_fit_second_rate(
        &self,
        pair: &ConePair,
        profile: &ProfiledGaussianScale,
    ) -> Result<f64, String> {
        let first = self.first;
        let fixed_beta = match &pair.fixed_beta {
            Some(fixed_beta) => fixed_beta.a,
            None if pair.i == pair.j => first.cost_rates[pair.i],
            None => 0.0,
        };
        let response = first.scores[pair.i].dot(&first.mode_responses[pair.j]);
        let face = first.face_pair(pair.i, pair.j)?.map_or(0.0, |face| face.cost_rate);
        Ok(profile.data_fit_second_rate(
            first.cost_rates[pair.i],
            first.cost_rates[pair.j],
            fixed_beta - response + face,
        ))
    }
}
