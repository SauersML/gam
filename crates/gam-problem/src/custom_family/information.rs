//! The information that a family's Jeffreys prior reads, and its derivatives in the coefficients.

use super::family_trait::{
    ContractedTraceHessianAtSnapshot, CustomFamily, jeffreys_rotated_axis_rows,
};
use crate::{ParameterBlockSpec, ParameterBlockState};
use ndarray::{Array1, Array2, ArrayView2};
use std::sync::{Arc, OnceLock};

/// The information `I(β)` of a Jeffreys term `Φ = ½ log|Zᵀ I Z|₊` at one set of block states.
///
/// The term reads `I` and its derivatives many times at one mode. The object evaluates its rows
/// when they are first read, only as deep as they are read, and every reader shares them.
///
/// `along` holds fixed coefficient directions, and `M` is the derivative of `I` along all of them.
/// [`CustomFamily::jeffreys_information_order`] is the number of derivatives a family has. What
/// goes beyond it is an error.
pub trait Information: Send + Sync {
    /// `M`.
    fn matrix(&self, along: &[&Array1<f64>]) -> Result<Array2<f64>, String>;

    /// `vec(sym(Uᵀ D_a M U))` in row `a`, for every coefficient `a` and the columns `U` of
    /// `basis`. The prior reads the derivatives along the coefficients in this form alone, so a
    /// family whose rows give it directly builds no `p × p` matrix for each of them (#1082).
    fn along_each_within(
        &self,
        along: &[&Array1<f64>],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String>;

    /// `∇_β tr(W I)` for a symmetric `W`. `None` where the rows have no pass for it.
    fn trace_gradient(&self, weight: &Array2<f64>) -> Result<Option<Array1<f64>>, String>;

    /// Form what every [`Self::trace_curvature`] at these states shares. A caller that asks for
    /// several side by side calls this first, so that none of them forms it again.
    fn prepare_traces(&self) -> Result<(), String> {
        Ok(())
    }

    /// `∇²_β tr(W M)` for a symmetric `W`, which need not be positive. `None` where the rows have
    /// no pass for it.
    fn trace_curvature(
        &self,
        weight: &Array2<f64>,
        along: &[&Array1<f64>],
    ) -> Result<Option<Array2<f64>>, String>;

    /// [`Self::along_each_within`] along each of `directions` alone, handed to `consume` with its
    /// index. Only one result is alive at a time, and what the directions share is formed once.
    fn each_along_within(
        &self,
        directions: &[Array1<f64>],
        basis: ArrayView2<'_, f64>,
        consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
    ) -> Result<(), String> {
        for (index, direction) in directions.iter().enumerate() {
            consume(index, self.along_each_within(&[direction], basis)?)?;
        }
        Ok(())
    }

    /// `⟨D_a D_u I, W_b⟩` for every coefficient `a` and each `W_b` of `weights`, one matrix for
    /// every `u` of `directions`. `None` where the rows have no pass for it, and `weights` is then
    /// not formed.
    fn along_each_against(
        &self,
        directions: &[Array1<f64>],
        weights: &dyn Fn() -> Vec<Array2<f64>>,
    ) -> Result<Option<Vec<Array2<f64>>>, String>;

    /// `Σ_a ⟨Uᵀ D_c D_a I U, W_a⟩` over the coefficients `c`, and `Σ_a ⟨Uᵀ D_k D_l D_a I U, W_a⟩`
    /// over the columns `k`, `l` of `directions`, with `W_a` in row `a` of `weights`. `None` where
    /// the rows have no pass for it.
    fn traced_along_each(
        &self,
        basis: ArrayView2<'_, f64>,
        weights: &Array2<f64>,
        directions: &Array2<f64>,
    ) -> Result<Option<(Array1<f64>, Array2<f64>)>, String>;
}

/// The information of a family that states it through the separate hooks of [`CustomFamily`].
pub(crate) struct InformationOfHooks<F> {
    family: F,
    states: Vec<ParameterBlockState>,
    specs: Vec<ParameterBlockSpec>,
    /// The family's trace contraction prepared at these states, where it has one (gam#2979).
    trace: OnceLock<Option<Arc<dyn ContractedTraceHessianAtSnapshot>>>,
}

impl<F: CustomFamily + Clone> InformationOfHooks<F> {
    pub(crate) fn new(
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Self {
        Self {
            family: family.clone(),
            states: states.to_vec(),
            specs: specs.to_vec(),
            trace: OnceLock::new(),
        }
    }
}

fn missing(directions: usize) -> String {
    format!(
        "the active Jeffreys term requires the exact derivative of its information along \
         {directions} directions, which the family does not supply"
    )
}

impl<F: CustomFamily + Send + Sync> Information for InformationOfHooks<F> {
    fn matrix(&self, along: &[&Array1<f64>]) -> Result<Array2<f64>, String> {
        let Self { family, states, specs, .. } = self;
        match *along {
            [] => family.joint_jeffreys_information_with_specs(states, specs)?,
            [u] => family
                .joint_jeffreys_information_directional_derivative_with_specs(states, specs, u)?,
            [u, v] => family.joint_jeffreys_information_second_directional_derivative_with_specs(
                states, specs, u, v,
            )?,
            _ => None,
        }
        .ok_or_else(|| missing(along.len()))
    }

    fn along_each_within(
        &self,
        along: &[&Array1<f64>],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let Self { family, states, specs, .. } = self;
        let rows = match *along {
            [] => match family.jeffreys_rotated_first_derivative() {
                Some(own) => Some(own.first_directional_rotated_all_axes(states, specs, basis)?),
                None => family
                    .joint_jeffreys_information_directional_derivative_all_axes_with_specs(
                        states, specs,
                    )?
                    .map(|axes| jeffreys_rotated_axis_rows(&axes, basis))
                    .transpose()?,
            },
            [u] => {
                let mut rows = None;
                let complete = family
                    .joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
                        states,
                        specs,
                        std::slice::from_ref(u),
                        basis,
                        &mut |_, found| {
                            rows = Some(found);
                            Ok(())
                        },
                    )?;
                rows.filter(|_| complete)
            }
            [u, v] => match family.jeffreys_third_information_derivative() {
                Some(own) => {
                    own.third_directional_rotated_all_axes(states, specs, u, v, basis)?
                }
                None => None,
            },
            _ => None,
        };
        rows.ok_or_else(|| missing(along.len() + 1))
    }

    fn trace_gradient(&self, weight: &Array2<f64>) -> Result<Option<Array1<f64>>, String> {
        self.family.joint_jeffreys_information_trace_slope_with_specs(
            &self.states,
            &self.specs,
            weight,
        )
    }

    fn prepare_traces(&self) -> Result<(), String> {
        if self.trace.get().is_none() {
            // Formed outside the cell: the pass runs in parallel itself, and a worker that waited
            // for the cell inside it could wait for itself.
            let prepared = self
                .family
                .joint_jeffreys_information_contracted_trace_hessian_at_snapshot(
                    &self.states,
                    &self.specs,
                )?;
            self.trace.get_or_init(|| prepared);
        }
        Ok(())
    }

    fn trace_curvature(
        &self,
        weight: &Array2<f64>,
        along: &[&Array1<f64>],
    ) -> Result<Option<Array2<f64>>, String> {
        let Self { family, states, specs, .. } = self;
        match *along {
            [] => {
                self.prepare_traces()?;
                match self.trace.get().and_then(Option::as_ref) {
                    Some(prepared) => prepared.contract(weight),
                    None => family.joint_jeffreys_information_contracted_trace_hessian_with_specs(
                        states, specs, weight,
                    ),
                }
            }
            [u] => match family.jeffreys_third_information_derivative() {
                Some(own) => own.contracted_trace_hessian_directional(states, specs, weight, u),
                None => Ok(None),
            },
            [u, v] => match family.jeffreys_completion_outer_derivatives() {
                Some(own) => {
                    own.contracted_trace_hessian_second_directional(states, specs, weight, u, v)
                }
                None => Ok(None),
            },
            _ => Err(missing(along.len() + 2)),
        }
    }

    fn each_along_within(
        &self,
        directions: &[Array1<f64>],
        basis: ArrayView2<'_, f64>,
        consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
    ) -> Result<(), String> {
        let complete = self
            .family
            .joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
                &self.states,
                &self.specs,
                directions,
                basis,
                consume,
            )?;
        if complete { Ok(()) } else { Err(missing(2)) }
    }

    fn along_each_against(
        &self,
        directions: &[Array1<f64>],
        weights: &dyn Fn() -> Vec<Array2<f64>>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let Some(own) = self.family.jeffreys_axis_contractions() else {
            return Ok(None);
        };
        let mut contracted = Vec::with_capacity(directions.len());
        own.second_directional_axis_contractions_each(
            &self.states,
            &self.specs,
            directions,
            weights,
            &mut |index, matrix| {
                assert_eq!(index, contracted.len(), "the directions are answered in order");
                contracted.push(matrix);
                Ok(())
            },
        )?;
        Ok(Some(contracted))
    }

    fn traced_along_each(
        &self,
        basis: ArrayView2<'_, f64>,
        weights: &Array2<f64>,
        directions: &Array2<f64>,
    ) -> Result<Option<(Array1<f64>, Array2<f64>)>, String> {
        match self.family.jeffreys_third_information_derivative() {
            Some(own) => {
                own.traced_axis_derivatives(&self.states, &self.specs, basis, weights, directions)
            }
            None => Ok(None),
        }
    }
}
