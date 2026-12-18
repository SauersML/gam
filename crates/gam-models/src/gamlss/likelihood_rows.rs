//! The likelihood rows of a family at one set of block states, and all that the
//! joint Newton solve and the outer search ask of the joint Hessian, from one
//! evaluation of them. A family supplies its rows; [`joint_hessian_hooks`] writes
//! the rest of the exact-Newton interface.

use super::channel_rows::Channels;
use super::*;
use gam_problem::HyperOperator;
use std::sync::OnceLock;

/// The likelihood rows at one set of block states, and the bases
/// `B(q0), B′(q0), …` that their wiggle channels read; none without a wiggle.
pub(crate) struct LikelihoodRows<R> {
    pub(crate) rows: Vec<R>,
    pub(crate) basis: Vec<Arc<Array2<f64>>>,
}

impl<R: Sync> LikelihoodRows<R> {
    /// The channels of these rows: each of `blocks` reads its own coefficients,
    /// the wiggle's bases read the block after them.
    pub(crate) fn channels(&self, blocks: &[SharedDesign]) -> Result<Channels, String> {
        for block in blocks {
            let design = block.matrix();
            if design.nrows() != self.rows.len() {
                return Err(GamlssError::DimensionMismatch {
                    reason: format!(
                        "a design of {} rows does not fit {} likelihood rows",
                        design.nrows(),
                        self.rows.len()
                    ),
                }
                .into());
            }
        }
        Ok(Channels::new(blocks, &self.basis))
    }

    /// The channels of these rows where a block may bring several: each of `designs`
    /// reads its own coefficients of its block, the wiggle's bases those of the block
    /// after them.
    pub(crate) fn reading(&self, designs: &[ChannelDesign], starts: &[usize]) -> Channels {
        let blocks = designs.iter().map(|channel| channel.block + 1).max().unwrap_or(0);
        let predictors = designs.iter();
        let predictors = predictors
            .map(|channel| (starts[channel.block] + channel.first, channel.design.clone()));
        let wiggle = self.basis.iter();
        let wiggle = wiggle.map(|basis| (starts[blocks], SharedDesign::new(basis.clone())));
        Channels::reading(predictors.chain(wiggle))
    }

    /// The gradient of the loss.
    pub(crate) fn gradient<const K: usize>(
        &self,
        blocks: &[SharedDesign],
    ) -> Result<Array1<f64>, String>
    where
        R: ChannelRow<K>,
    {
        self.channels(blocks)?.gradient::<K, R>(&self.rows)
    }

    /// The Hessian of the loss.
    pub(crate) fn hessian<const K: usize>(
        &self,
        blocks: &[SharedDesign],
    ) -> Result<Array2<f64>, String>
    where
        R: ChannelRow<K>,
    {
        Ok(self.channels(blocks)?.hessian::<K, R>(&self.rows)?.to_dense())
    }

    /// The derivative of the Hessian along `u`.
    pub(crate) fn hessian_along<const K: usize>(
        &self,
        blocks: &[SharedDesign],
        u: &Array1<f64>,
    ) -> Result<Array2<f64>, String>
    where
        R: ChannelRow<K>,
    {
        let along = std::slice::from_ref(u);
        let channels = self.channels(blocks)?;
        Ok(channels.hessians_along::<K, R>(along, &self.rows)?.remove(0).to_dense())
    }

    /// The second derivative of the Hessian along `u` and `v`.
    pub(crate) fn hessian_along_both<const K: usize>(
        &self,
        blocks: &[SharedDesign],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String>
    where
        R: ChannelRow<K>,
    {
        let along = [(u.clone(), v.clone())];
        let channels = self.channels(blocks)?;
        Ok(channels.hessians_along_both::<K, R>(&along, &self.rows)?.remove(0).to_dense())
    }

    /// The Hessian of these rows as the information of a Jeffreys term.
    pub(crate) fn information<const K: usize>(
        self,
        blocks: &[SharedDesign],
    ) -> Result<Box<dyn JeffreysInformation>, String>
    where
        R: ChannelRow<K> + 'static,
    {
        let channels = self.channels(blocks)?;
        Ok(Box::new(RowInformation::<K, R> { channels, rows: self.rows }))
    }
}

/// The derivatives of an information along every coefficient `a`, as the Jeffreys term reads them.
pub(crate) trait JeffreysInformation {
    /// `vec(Uᵀ D_a M U)`, one row for each `a`, with `M` the information's derivative along the
    /// directions of `fixed`.
    fn along_each_within(
        &self,
        fixed: &[&Array1<f64>],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String>;

    /// `⟨D_a D_u I, W_b⟩` for each `W_b` of `weights`, one matrix for every `u` of `directions`.
    fn along_each_against(
        &self,
        directions: &[Array1<f64>],
        weights: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>, String>;
}

/// An information `Xᵀ M X`, `M` the curvature of `rows` in their `K` channels.
pub(crate) struct RowInformation<const K: usize, R: ChannelRow<K>> {
    pub(crate) channels: Channels,
    pub(crate) rows: Vec<R>,
}

impl<const K: usize, R: ChannelRow<K> + Sync> JeffreysInformation for RowInformation<K, R> {
    fn along_each_within(
        &self,
        fixed: &[&Array1<f64>],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        self.channels.along_each_within::<K, R>(fixed, basis, &self.rows)
    }

    fn along_each_against(
        &self,
        directions: &[Array1<f64>],
        weights: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>, String> {
        self.channels.along_each_against::<K, R>(directions, weights, &self.rows)
    }
}

/// The design one channel reads and the block whose coefficients it takes, from the
/// `first` on. A block's ψ derivatives may stack several copies of the data's rows;
/// `copy` is the channel's among those `copies`.
pub(crate) struct ChannelDesign {
    pub(crate) design: SharedDesign,
    pub(crate) block: usize,
    pub(crate) first: usize,
    pub(crate) copy: usize,
    pub(crate) copies: usize,
}

/// A family whose likelihood row reads the predictors of its first blocks and,
/// where it has one, a monotone wiggle on top of them.
pub(crate) trait ChannelRowFamily<const K: usize>:
    CustomFamily + Clone + Send + Sync + 'static
{
    type Row: ChannelRow<K> + Copy + Send + Sync;

    /// How many blocks bring a design of their own.
    const PREDICTORS: usize;

    /// Whether the joint-Hessian workspace reports how large the terms of the
    /// score are, for the rounding band of a sum that vanishes at the mode.
    const MEASURES_SCORE_TERMS: bool = false;

    /// The most coefficient directions [`Self::likelihood_rows`] goes to. The
    /// third is for a Jeffreys information that is the observed Hessian.
    const DIRECTIONS: usize = 2;

    /// The designs of the channels before the wiggle's, in block order. By
    /// default each predictor block is one channel.
    fn channel_designs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        policy: &gam_runtime::resource::ResourcePolicy,
    ) -> Result<Vec<ChannelDesign>, String> {
        assert_eq!(block_states.len(), specs.len(), "one state per block");
        let predictors = specs[..Self::PREDICTORS].iter().enumerate();
        predictors
            .map(|(block, spec)| {
                let design = spec.design.try_to_dense_arc_with_policy(&spec.name, policy)?;
                Ok(ChannelDesign {
                    design: SharedDesign::new(design),
                    block,
                    first: 0,
                    copy: 0,
                    copies: 1,
                })
            })
            .collect()
    }

    /// The rows at `block_states`, deep enough for the Hessian and its
    /// derivatives along up to `directions` coefficient directions.
    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<Self::Row>, String>;

    /// The information of the family's Jeffreys term, for derivatives along up to `directions`
    /// coefficient directions: the observed Hessian, where a family has no other.
    fn jeffreys_information(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: usize,
    ) -> Result<Box<dyn JeffreysInformation>, String> {
        let designs = predictor_designs::<K, Self>(self, specs)?;
        self.likelihood_rows(block_states, directions)?.information::<K>(&designs)
    }
}

/// The designs of the predictor blocks as the solve has them. The solve sizes its
/// coefficient vector from the specs it hands the family, and the
/// identifiability audit can drop columns from the designs a family was built
/// with, so these are the only right ones (#1504, #3015).
pub(crate) fn predictor_designs<const K: usize, F: ChannelRowFamily<K>>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Result<Vec<SharedDesign>, String> {
    match specs.get(..F::PREDICTORS) {
        Some(specs) => Ok(specs.iter().map(|spec| SharedDesign::new(&spec.design)).collect()),
        None => Err(GamlssError::DimensionMismatch {
            reason: format!(
                "{} reads the designs of {} blocks, got {} specs",
                std::any::type_name_of_val(family),
                F::PREDICTORS,
                specs.len()
            ),
        }
        .into()),
    }
}

/// The log-likelihood and its gradient at `block_states`.
pub(crate) fn joint_gradient<const K: usize, F: ChannelRowFamily<K>>(
    family: &F,
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
    let designs = predictor_designs(family, specs)?;
    let loss_gradient = family.likelihood_rows(block_states, 0)?.gradient(&designs)?;
    Ok(Some(ExactNewtonJointGradientEvaluation {
        log_likelihood: family.log_likelihood_only(block_states)?,
        gradient: -loss_gradient,
    }))
}

/// The joint-Hessian workspace of `family` at `block_states`.
pub(crate) fn hessian_workspace<const K: usize, F: ChannelRowFamily<K>>(
    family: &F,
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
    let blocks = predictor_designs(family, specs)?;
    let rows = family.likelihood_rows(block_states, 0)?;
    let channels = rows.channels(&blocks)?;
    let hessian = channels.hessian::<K, F::Row>(&rows.rows)?;
    Ok(Some(Arc::new(JointHessianWorkspace::<K, F> {
        family: family.clone(),
        block_states: block_states.to_vec(),
        blocks,
        value: (channels, rows.rows),
        hessian,
        derivatives: OnceLock::new(),
    })))
}

/// The matrix-free joint Hessian at fixed block states, with its derivatives.
struct JointHessianWorkspace<const K: usize, F: ChannelRowFamily<K>> {
    family: F,
    block_states: Vec<ParameterBlockState>,
    blocks: Vec<SharedDesign>,
    /// The channels and rows of the gradient and the Hessian.
    value: (Channels, Vec<F::Row>),
    hessian: RowCoeffOperator,
    /// The channels and rows of the derivatives, built on the first request so
    /// that a value-only evaluation never builds them (#2940).
    derivatives: OnceLock<(Channels, Vec<F::Row>)>,
}

impl<const K: usize, F: ChannelRowFamily<K>> JointHessianWorkspace<K, F> {
    /// Two concurrent first requests may both build the rows; every operator
    /// reads the ones that were kept, so all share one set of design identities.
    fn derivatives(&self) -> Result<&(Channels, Vec<F::Row>), String> {
        if let Some(built) = self.derivatives.get() {
            return Ok(built);
        }
        let rows = self.family.likelihood_rows(&self.block_states, 2)?;
        let channels = rows.channels(&self.blocks)?;
        Ok(self.derivatives.get_or_init(|| (channels, rows.rows)))
    }
}

fn shared(operator: RowCoeffOperator) -> Option<Arc<dyn HyperOperator>> {
    Some(Arc::new(operator))
}

impl<const K: usize, F: ChannelRowFamily<K>> ExactNewtonJointHessianWorkspace
    for JointHessianWorkspace<K, F>
{
    /// A family that answers its joint gradient analytically never builds the
    /// working sets that would carry the score of the certified mode to the
    /// constrained posterior, so the workspace hands it over (#2474).
    fn joint_gradient_evaluation(
        &self,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        let (channels, rows) = &self.value;
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: self.family.log_likelihood_only(&self.block_states)?,
            gradient: -channels.gradient::<K, F::Row>(rows)?,
        }))
    }

    /// At a mode the assembled gradient is near zero while each row's term is of
    /// order `|y − μ|/σ²`, which grows without bound as σ shrinks against the
    /// response. A noise SD at 1e-4 of the spread gives terms near 1e4 in the
    /// standardized fit, so the sum rounds at about 1e-10, and a band built on the
    /// assembled gradient asked the inner solve for a residual of 1e-11 that its
    /// arithmetic cannot represent.
    fn joint_gradient_accumulation(
        &self,
    ) -> Result<Option<gam_linalg::roundoff::GradientAccumulation>, String> {
        if !F::MEASURES_SCORE_TERMS {
            return Ok(None);
        }
        let (channels, rows) = &self.value;
        Ok(Some(gam_linalg::roundoff::GradientAccumulation {
            accumulation_depth: rows.len(),
            absolute_sums: channels.score_term_sums::<K, F::Row>(rows),
        }))
    }

    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.hessian.to_dense()))
    }

    fn directional_derivative(&self, u: &Array1<f64>) -> Result<Option<Array2<f64>>, String> {
        Ok(self
            .directional_derivative_operator(u)?
            .map(|operator| operator.to_dense()))
    }

    fn directional_derivative_operator(
        &self,
        u: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        Ok(self.directional_derivative_operators(std::slice::from_ref(u))?.remove(0))
    }

    fn directional_derivative_operators(
        &self,
        directions: &[Array1<f64>],
    ) -> Result<Vec<Option<Arc<dyn HyperOperator>>>, String> {
        let (channels, rows) = self.derivatives()?;
        let operators = channels.hessians_along::<K, F::Row>(directions, rows)?;
        Ok(operators.into_iter().map(shared).collect())
    }

    fn second_directional_derivative(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(self
            .second_directional_derivative_operator(u, v)?
            .map(|operator| operator.to_dense()))
    }

    fn second_directional_derivative_operator(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        let pair = (u.clone(), v.clone());
        Ok(self.second_directional_derivative_operators(&[pair])?.remove(0))
    }

    fn second_directional_derivative_operators(
        &self,
        pairs: &[(Array1<f64>, Array1<f64>)],
    ) -> Result<Vec<Option<Arc<dyn HyperOperator>>>, String> {
        let (channels, rows) = self.derivatives()?;
        let operators = channels.hessians_along_both::<K, F::Row>(pairs, rows)?;
        Ok(operators.into_iter().map(shared).collect())
    }

    fn projected_second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Option<Array1<f64>>, String> {
        let (channels, rows) = self.derivatives()?;
        let traces = channels.second_correction_traces::<K, F::Row>(
            factor,
            second_modes,
            directions,
            pairs,
            rows,
        )?;
        Ok(Some(traces))
    }
}

/// The exact-Newton hooks of a [`ChannelRowFamily`]: the joint gradient, the
/// joint Hessian, its two directional derivatives and the workspace that holds
/// them, all off the family's rows and the designs of the specs.
///
/// With `stored: a, b` it adds the hooks that callers without specs use, which run
/// on the designs the family was built with, the fields `a` and `b`.
macro_rules! joint_hessian_hooks {
    () => {
        fn exact_newton_joint_gradient_evaluation(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
        ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
            likelihood_rows::joint_gradient(self, block_states, specs)
        }

        fn exact_newton_joint_hessian_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
        ) -> Result<Option<Array2<f64>>, String> {
            let designs = likelihood_rows::predictor_designs(self, specs)?;
            self.likelihood_rows(block_states, 0)?.hessian(&designs).map(Some)
        }

        fn exact_newton_joint_hessian_directional_derivative_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            u: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            let designs = likelihood_rows::predictor_designs(self, specs)?;
            self.likelihood_rows(block_states, 1)?.hessian_along(&designs, u).map(Some)
        }

        fn exact_newton_joint_hessian_second_directional_derivative_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            u: &Array1<f64>,
            v: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            let designs = likelihood_rows::predictor_designs(self, specs)?;
            self.likelihood_rows(block_states, 2)?.hessian_along_both(&designs, u, v).map(Some)
        }

        fn exact_newton_joint_hessian_workspace(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
        ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
            likelihood_rows::hessian_workspace(self, block_states, specs)
        }
    };
    (stored: $location:ident, $log_scale:ident) => {
        joint_hessian_hooks!();

        fn exact_newton_joint_hessian(
            &self,
            block_states: &[ParameterBlockState],
        ) -> Result<Option<Array2<f64>>, String> {
            let (Some(location), Some(log_scale)) = (&self.$location, &self.$log_scale) else {
                return Ok(None);
            };
            let designs = [SharedDesign::new(location), SharedDesign::new(log_scale)];
            self.likelihood_rows(block_states, 0)?.hessian(&designs).map(Some)
        }

        fn exact_newton_joint_hessian_directional_derivative(
            &self,
            block_states: &[ParameterBlockState],
            u: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            let (Some(location), Some(log_scale)) = (&self.$location, &self.$log_scale) else {
                return Ok(None);
            };
            let designs = [SharedDesign::new(location), SharedDesign::new(log_scale)];
            self.likelihood_rows(block_states, 1)?.hessian_along(&designs, u).map(Some)
        }

        fn exact_newton_joint_hessiansecond_directional_derivative(
            &self,
            block_states: &[ParameterBlockState],
            u: &Array1<f64>,
            v: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            let (Some(location), Some(log_scale)) = (&self.$location, &self.$log_scale) else {
                return Ok(None);
            };
            let designs = [SharedDesign::new(location), SharedDesign::new(log_scale)];
            self.likelihood_rows(block_states, 2)?.hessian_along_both(&designs, u, v).map(Some)
        }
    };
}
pub(crate) use joint_hessian_hooks;

/// The hooks of a family's `jeffreys_information`: its derivatives along every coefficient, each
/// from one walk over the rows. [`jeffreys_information_forms`] implements the traits that two of
/// them hand out.
macro_rules! jeffreys_information_hooks {
    () => {
        fn joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            directions: &[Array1<f64>],
            basis: ndarray::ArrayView2<'_, f64>,
            consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
        ) -> Result<bool, String> {
            let information = self.jeffreys_information(block_states, specs, 2)?;
            for (index, u) in directions.iter().enumerate() {
                consume(index, information.along_each_within(&[u], basis)?)?;
            }
            Ok(true)
        }

        fn jeffreys_rotated_first_derivative(
            &self,
        ) -> Option<&dyn crate::custom_family::JeffreysRotatedFirstDerivative> {
            Some(self)
        }

        fn jeffreys_axis_contractions(
            &self,
        ) -> Option<&dyn crate::custom_family::JeffreysAxisContractions> {
            Some(self)
        }
    };
}
pub(crate) use jeffreys_information_hooks;

/// The traits behind [`jeffreys_information_hooks`] and, with `third`, the third derivative of
/// the information, which a family has whose rows go to three directions.
macro_rules! jeffreys_information_forms {
    ($family:ty) => {
        impl crate::custom_family::JeffreysRotatedFirstDerivative for $family {
            fn first_directional_rotated_all_axes(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                basis: ndarray::ArrayView2<'_, f64>,
            ) -> Result<Array2<f64>, String> {
                self.jeffreys_information(block_states, specs, 1)?.along_each_within(&[], basis)
            }
        }

        impl crate::custom_family::JeffreysAxisContractions for $family {
            fn second_directional_axis_contractions_each(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                directions: &[Array1<f64>],
                kernels: &dyn Fn() -> Vec<Array2<f64>>,
                consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
            ) -> Result<(), String> {
                let information = self.jeffreys_information(block_states, specs, 2)?;
                let contractions = information.along_each_against(directions, &kernels())?;
                let mut contractions = contractions.into_iter().enumerate();
                contractions.try_for_each(|(index, contraction)| consume(index, contraction))
            }
        }
    };
    ($family:ty, third) => {
        jeffreys_information_forms!($family);

        impl crate::custom_family::JeffreysThirdInformationDerivative for $family {
            fn third_directional_all_axes(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                u: &Array1<f64>,
                v: &Array1<f64>,
            ) -> Result<Option<Vec<Array2<f64>>>, String> {
                let p = u.len();
                let rows = self.jeffreys_information(block_states, specs, 3)?;
                let rows = rows.along_each_within(&[u, v], Array2::eye(p).view())?;
                let axis = |row: ndarray::ArrayView1<'_, f64>| {
                    row.to_owned().into_shape_with_order((p, p)).expect("p² entries to a row")
                };
                Ok(Some(rows.outer_iter().map(axis).collect()))
            }

            fn third_directional_rotated_all_axes(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                u: &Array1<f64>,
                v: &Array1<f64>,
                basis: ndarray::ArrayView2<'_, f64>,
            ) -> Result<Option<Array2<f64>>, String> {
                let information = self.jeffreys_information(block_states, specs, 3)?;
                information.along_each_within(&[u, v], basis).map(Some)
            }
        }
    };
}
pub(crate) use jeffreys_information_forms;
