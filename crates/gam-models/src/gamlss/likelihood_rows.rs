//! The likelihood rows of a family at one set of block states, and all that the
//! joint Newton solve and the outer search ask of the joint Hessian, from one
//! evaluation of them. A family supplies its rows; [`joint_hessian_hooks`] writes
//! the rest of the exact-Newton interface.

use super::channel_rows::{Channels, RowLoss};
use super::*;
use gam_linalg::roundoff::GradientAccumulation;
use gam_problem::{EvalMode, HyperOperator, ProjectedFactorCache, ProjectedFactorKey};
use gam_runtime::resource::RayonSafeOnce;
use std::sync::atomic::{AtomicU64, Ordering};

/// The likelihood rows at one set of block states, and the bases
/// `B(q0), B′(q0), …` that their wiggle channels read; none without a wiggle.
pub(crate) struct LikelihoodRows<R> {
    pub(crate) rows: Vec<R>,
    pub(crate) basis: Vec<Arc<Array2<f64>>>,
}

impl<R: Send + Sync> LikelihoodRows<R> {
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

    /// The loss of these rows in the coefficients that they read through `blocks`.
    pub(crate) fn derivatives<const K: usize>(
        self,
        blocks: &[SharedDesign],
    ) -> Result<Box<dyn PointDerivatives>, String>
    where
        R: ChannelRow<K> + 'static,
    {
        let channels = self.channels(blocks)?;
        Ok(Box::new(PointRows::<K, R> { channels, rows: self.rows }))
    }
}

/// A loss at one set of block states, in the coefficients: its gradient `s`, its Hessian `H` and
/// the derivatives of `H` that the outer search and the Jeffreys term read. The rows of an
/// expected information have no loss, and report the gradient zero.
pub(crate) trait PointDerivatives: Send + Sync {
    /// `s`.
    fn gradient(&self) -> Result<Array1<f64>, String>;

    /// The sizes of the terms that `s` sums.
    fn gradient_accumulation(&self) -> Result<GradientAccumulation, String>;

    /// The derivative of `H` along each of `along`: `H` itself, `D_u H`, `D_v D_u H`.
    fn drift(&self, along: &[&Array1<f64>]) -> Result<RowCoeffOperator, String>;

    /// `H`.
    fn hessian(&self) -> Result<Array2<f64>, String> {
        Ok(self.drift(&[])?.to_dense())
    }

    /// `D_u H`.
    fn hessian_along(&self, u: &Array1<f64>) -> Result<Array2<f64>, String> {
        Ok(self.drift(&[u])?.to_dense())
    }

    /// `D_v D_u H`.
    fn hessian_along_both(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        Ok(self.drift(&[u, v])?.to_dense())
    }

    /// The gradient of `tr(Fᵀ H F)` for a fixed `F`.
    fn trace_gradient(&self, factor: &Array2<f64>) -> Result<Array1<f64>, String>;

    /// That gradient and the second derivative of the same trace.
    fn trace_derivatives(
        &self,
        factor: &Array2<f64>,
    ) -> Result<(Array1<f64>, RowCoeffOperator), String>;

    /// The slope of `tr(W H)` for a fixed `W`.
    fn trace_slope(&self, weight: &Array2<f64>) -> Result<Array1<f64>, String>;

    /// The second derivative of `tr(W H)` for a fixed `W`.
    fn trace_curvature(&self, weight: &Array2<f64>) -> Result<Array2<f64>, String>;

    /// `vec(Uᵀ D_a M U)`, one row for each coefficient `a`, with `M` the derivative of `H` along
    /// the directions of `fixed`.
    fn along_each_within(
        &self,
        fixed: &[&Array1<f64>],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String>;

    /// `D_a M` for every coefficient `a`, with that `M`.
    fn along_each(&self, fixed: &[&Array1<f64>]) -> Result<Vec<Array2<f64>>, String>;

    /// `⟨D_a D_u H, W_b⟩` for every coefficient `a` and each `W_b` of `weights`, one matrix for
    /// every `u` of `directions`.
    fn along_each_against(
        &self,
        directions: &[Array1<f64>],
        weights: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>, String>;
}

/// The rows of a loss and the channels that they read the coefficients through.
pub(crate) struct PointRows<const K: usize, R: RowLoss<K>> {
    pub(crate) channels: Channels,
    pub(crate) rows: Vec<R>,
}

impl<const K: usize, R: RowLoss<K> + Send + Sync> PointDerivatives for PointRows<K, R> {
    fn gradient(&self) -> Result<Array1<f64>, String> {
        self.channels.gradient::<K, R>(&self.rows)
    }

    fn gradient_accumulation(&self) -> Result<GradientAccumulation, String> {
        self.channels.gradient_accumulation::<K, R>(&self.rows)
    }

    fn drift(&self, along: &[&Array1<f64>]) -> Result<RowCoeffOperator, String> {
        self.channels.drift::<K, R>(along, &self.rows)
    }

    fn trace_gradient(&self, factor: &Array2<f64>) -> Result<Array1<f64>, String> {
        self.channels.trace_gradient::<K, R>(factor, &self.rows)
    }

    fn trace_derivatives(
        &self,
        factor: &Array2<f64>,
    ) -> Result<(Array1<f64>, RowCoeffOperator), String> {
        self.channels.trace_derivatives::<K, R>(factor, &self.rows)
    }

    fn trace_slope(&self, weight: &Array2<f64>) -> Result<Array1<f64>, String> {
        self.channels.trace_slope::<K, R>(weight, &self.rows)
    }

    fn trace_curvature(&self, weight: &Array2<f64>) -> Result<Array2<f64>, String> {
        Ok(self.channels.trace_curvature::<K, R>(weight, &self.rows)?.to_dense())
    }

    fn along_each_within(
        &self,
        fixed: &[&Array1<f64>],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        self.channels.along_each_within::<K, R>(fixed, basis, &self.rows)
    }

    fn along_each(&self, fixed: &[&Array1<f64>]) -> Result<Vec<Array2<f64>>, String> {
        let p = self.channels.coefficient_count();
        let axes = self.along_each_within(fixed, Array2::eye(p).view())?;
        let axis = |row: ArrayView1<'_, f64>| {
            row.to_owned().into_shape_with_order((p, p)).expect("p² entries to a row")
        };
        Ok(axes.outer_iter().map(axis).collect())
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
    ) -> Result<Vec<ChannelDesign>, String> {
        assert_eq!(block_states.len(), specs.len(), "one state per block");
        let predictors = specs[..Self::PREDICTORS].iter().enumerate();
        predictors
            .map(|(block, spec)| {
                let design = spec.design.try_to_dense_arc(&spec.name)?;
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
    ) -> Result<Box<dyn PointDerivatives>, String> {
        let designs = predictor_designs::<K, Self>(self, specs)?;
        self.likelihood_rows(block_states, directions)?.derivatives(&designs)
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
    let loss_gradient = family.likelihood_rows(block_states, 0)?.derivatives(&designs)?.gradient()?;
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
    let score_depth = F::MEASURES_SCORE_TERMS.then_some(rows.rows.len());
    let value = rows.derivatives(&blocks)?;
    let point = Arc::new((family.clone(), block_states.to_vec()));
    let at = Arc::clone(&point);
    Ok(Some(Arc::new(RowWorkspace::new(
        value,
        score_depth,
        move || at.0.log_likelihood_only(&at.1),
        move |directions| point.0.likelihood_rows(&point.1, directions)?.derivatives(&blocks),
    ))))
}

/// The joint Hessian at fixed block states and its derivatives, from rows that are evaluated
/// once for all who ask.
pub(crate) struct RowWorkspace {
    /// The loss to second order.
    value: Box<dyn PointDerivatives>,
    /// Where the terms of the score are reported, the depth that their sum counts at least.
    score_depth: Option<usize>,
    /// How to evaluate the log-likelihood, and its value once it was asked for.
    log_likelihood: Box<dyn Fn() -> Result<f64, String> + Send + Sync>,
    evaluated: RayonSafeOnce<Result<f64, String>>,
    /// The loss with rows deep enough for so many coefficient directions, one or two.
    deeper: Box<dyn Fn(usize) -> Result<Box<dyn PointDerivatives>, String> + Send + Sync>,
    hessian: RayonSafeOnce<Result<Array2<f64>, String>>,
    /// The losses for one and for two directions, built on the first request: a value-only
    /// evaluation never builds them (#2940).
    derivatives: [RayonSafeOnce<Result<Arc<dyn PointDerivatives>, String>>; 2],
    /// Names this workspace in a cache that the drifts of several states share.
    name: u64,
}

impl RowWorkspace {
    pub(crate) fn new(
        value: Box<dyn PointDerivatives>,
        score_depth: Option<usize>,
        log_likelihood: impl Fn() -> Result<f64, String> + Send + Sync + 'static,
        deeper: impl Fn(usize) -> Result<Box<dyn PointDerivatives>, String> + Send + Sync + 'static,
    ) -> Self {
        static NEXT_NAME: AtomicU64 = AtomicU64::new(0);
        Self {
            value,
            score_depth,
            log_likelihood: Box::new(log_likelihood),
            evaluated: RayonSafeOnce::new(),
            deeper: Box::new(deeper),
            hessian: RayonSafeOnce::new(),
            derivatives: [const { RayonSafeOnce::new() }; 2],
            name: NEXT_NAME.fetch_add(1, Ordering::Relaxed),
        }
    }

    fn log_likelihood(&self) -> Result<f64, String> {
        self.evaluated.get_or_compute(|| (self.log_likelihood)()).clone()
    }

    /// The loss for derivatives along `directions` directions. Deeper rows serve as well.
    fn along(&self, directions: usize) -> Result<&Arc<dyn PointDerivatives>, String> {
        let kept = &self.derivatives[directions - 1..];
        let built = kept.iter().find_map(RayonSafeOnce::get);
        let built = built.unwrap_or_else(|| {
            kept[0].get_or_compute(|| (self.deeper)(directions).map(Arc::from))
        });
        built.as_ref().map_err(Clone::clone)
    }

    /// The derivative of the joint Hessian along each of `along`, one or two.
    fn drift(&self, along: Vec<Array1<f64>>) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        let loss = Arc::clone(self.along(along.len())?);
        let (operator, matrix) = (RayonSafeOnce::new(), RayonSafeOnce::new());
        Ok(Some(Arc::new(Drift { loss, name: self.name, along, operator, matrix })))
    }
}

/// `D_u H` or `D_v D_u H` of a loss.
///
/// With `t(β) = tr(Fᵀ H F)`, the trace `tr(Fᵀ D_u H F)` is `u·∇t`, and `tr(Fᵀ D_v D_u H F)` is
/// `uᵀ ∇²t v`. So all directions share the derivatives of `t`, which take one walk over the rows
/// and no numbers per row afterwards.
///
/// Over `n` rows and `p` coefficients a product with `k` columns takes `2npk` multiplications
/// through the rows. The matrix takes `np²/2` once, and `p²` for each column. So a product with
/// `p/4` columns or more reads the matrix, which then holds at most four times the numbers of the
/// product, and a narrower one the row coefficients. Each is formed on the first request.
///
/// The operator's interface returns plain numbers. Where a row has no finite derivative they are
/// NaN, and the reason goes to the log.
struct Drift {
    loss: Arc<dyn PointDerivatives>,
    name: u64,
    along: Vec<Array1<f64>>,
    operator: RayonSafeOnce<Option<RowCoeffOperator>>,
    matrix: RayonSafeOnce<Option<Array2<f64>>>,
}

fn logged<T>(result: Result<T, String>) -> Option<T> {
    result.map_err(|error| log::warn!("a derivative of the joint Hessian: {error}")).ok()
}

impl Drift {
    fn formed(&self) -> Option<RowCoeffOperator> {
        logged(self.loss.drift(&self.along.iter().collect::<Vec<_>>()))
    }

    fn operator(&self) -> Option<&RowCoeffOperator> {
        self.operator.get_or_compute(|| self.formed()).as_ref()
    }

    /// The row coefficients of a drift that is only read as a matrix are not kept.
    fn formed_matrix(&self) -> Option<Array2<f64>> {
        match self.operator.get() {
            Some(kept) => kept.as_ref().map(HyperOperator::to_dense),
            None => self.formed().map(|operator| operator.to_dense()),
        }
    }

    fn matrix(&self) -> Option<&Array2<f64>> {
        self.matrix.get_or_compute(|| self.formed_matrix()).as_ref()
    }

    /// Whether the matrix serves a reader of `columns` columns better than the rows do.
    fn is_read_as_matrix(&self, columns: usize) -> bool {
        4 * columns >= self.dim()
    }

    /// `∇t` as one column for one direction, `∇²t` for two.
    fn trace_derivative(&self, factor: &Array2<f64>) -> Array2<f64> {
        let p = self.dim();
        let (columns, derivative) = if self.along.len() == 1 {
            let gradient = self.loss.trace_gradient(factor);
            (1, gradient.map(|gradient| gradient.insert_axis(Axis(1))))
        } else {
            (p, self.loss.trace_derivatives(factor).map(|(_, curvature)| curvature.to_dense()))
        };
        logged(derivative).unwrap_or_else(|| Array2::from_elem((p, columns), f64::NAN))
    }

    fn trace(&self, derivative: &Array2<f64>) -> f64 {
        let first = derivative.t().dot(&self.along[0]);
        self.along.get(1).map_or_else(|| first.sum(), |second| first.dot(second))
    }
}

impl HyperOperator for Drift {
    fn dim(&self) -> usize {
        self.along[0].len()
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        let product = self.operator().map(|operator| operator.mul_vec(v));
        product.unwrap_or_else(|| Array1::from_elem(self.dim(), f64::NAN))
    }

    fn mul_mat(&self, factor: &Array2<f64>) -> Array2<f64> {
        let product = if self.is_read_as_matrix(factor.ncols()) {
            self.matrix().map(|matrix| fast_ab(matrix, factor))
        } else {
            self.operator().map(|operator| operator.mul_mat(factor))
        };
        product.unwrap_or_else(|| Array2::from_elem(factor.dim(), f64::NAN))
    }

    fn mul_basis_columns_into(&self, start: usize, mut out: ndarray::ArrayViewMut2<'_, f64>) {
        let columns = start..start + out.ncols();
        let written = if self.is_read_as_matrix(columns.len()) {
            self.matrix().map(|matrix| out.assign(&matrix.slice(s![.., columns])))
        } else {
            self.operator().map(|operator| operator.mul_basis_columns_into(start, out.view_mut()))
        };
        if written.is_none() {
            out.fill(f64::NAN);
        }
    }

    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        self.trace(&self.trace_derivative(factor))
    }

    fn trace_projected_factor_cached(
        &self,
        factor: &Array2<f64>,
        cache: &ProjectedFactorCache,
    ) -> f64 {
        let mut name = DefaultHasher::new();
        ("the trace of a joint Hessian", self.name, self.along.len()).hash(&mut name);
        let key = ProjectedFactorKey::from_factor_view(name.finish() as usize, factor.view());
        self.trace(&cache.get_or_insert_with(key, || self.trace_derivative(factor)))
    }

    fn to_dense(&self) -> Array2<f64> {
        let matrix = self.matrix.get().cloned().unwrap_or_else(|| self.formed_matrix());
        matrix.unwrap_or_else(|| Array2::from_elem((self.dim(), self.dim()), f64::NAN))
    }

    fn is_implicit(&self) -> bool {
        true
    }
}

impl ExactNewtonJointHessianWorkspace for RowWorkspace {
    /// The outer search asks for the derivatives from inside a parallel loop, where building
    /// the rows would hold up every other task.
    fn warm_up_outer_caches_for_mode(&self, mode: EvalMode) -> Result<(), String> {
        match mode {
            EvalMode::ValueOnly => Ok(()),
            EvalMode::ValueAndGradient => self.along(1).map(drop),
            EvalMode::ValueGradientHessian => self.along(2).map(drop),
        }
    }

    fn joint_log_likelihood_evaluation(&self) -> Result<Option<f64>, String> {
        self.log_likelihood().map(Some)
    }

    /// A family that answers its joint gradient analytically never builds the
    /// working sets that would carry the score of the certified mode to the
    /// constrained posterior, so the workspace hands it over (#2474).
    fn joint_gradient_evaluation(
        &self,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: self.log_likelihood()?,
            gradient: -self.value.gradient()?,
        }))
    }

    /// At a mode the assembled gradient is near zero while each row's term is of
    /// order `|y − μ|/σ²`, which grows without bound as σ shrinks against the
    /// response. A noise SD at 1e-4 of the spread gives terms near 1e4 in the
    /// standardized fit, so the sum rounds at about 1e-10, and a band built on the
    /// assembled gradient asked the inner solve for a residual of 1e-11 that its
    /// arithmetic cannot represent.
    fn joint_gradient_accumulation(&self) -> Result<Option<GradientAccumulation>, String> {
        let Some(least) = self.score_depth else {
            return Ok(None);
        };
        let mut terms = self.value.gradient_accumulation()?;
        terms.accumulation_depth = terms.accumulation_depth.max(least);
        Ok(Some(terms))
    }

    /// Several readers in one Newton cycle need the same matrix.
    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        self.hessian.get_or_compute(|| self.value.hessian()).clone().map(Some)
    }

    fn directional_derivative(&self, u: &Array1<f64>) -> Result<Option<Array2<f64>>, String> {
        self.along(1)?.hessian_along(u).map(Some)
    }

    fn directional_derivative_operator(
        &self,
        u: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        self.drift(vec![u.clone()])
    }

    fn second_directional_derivative(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.along(2)?.hessian_along_both(u, v).map(Some)
    }

    fn second_directional_derivative_operator(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        self.drift(vec![u.clone(), v.clone()])
    }

    fn projected_second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Option<Array1<f64>>, String> {
        let (gradient, curvature) = self.along(2)?.trace_derivatives(factor)?;
        let curvature = curvature.projected_matrix(directions);
        let traces = pairs.iter().zip(second_modes.columns());
        Ok(Some(traces.map(|(&(a, b), mode)| gradient.dot(&mode) + curvature[[a, b]]).collect()))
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
            self.likelihood_rows(block_states, 0)?.derivatives(&designs)?.hessian().map(Some)
        }

        fn exact_newton_joint_hessian_directional_derivative_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            u: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            let designs = likelihood_rows::predictor_designs(self, specs)?;
            self.likelihood_rows(block_states, 1)?.derivatives(&designs)?.hessian_along(u).map(Some)
        }

        fn exact_newton_joint_hessian_second_directional_derivative_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            u: &Array1<f64>,
            v: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            let designs = likelihood_rows::predictor_designs(self, specs)?;
            let loss = self.likelihood_rows(block_states, 2)?.derivatives(&designs)?;
            loss.hessian_along_both(u, v).map(Some)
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
            self.likelihood_rows(block_states, 0)?.derivatives(&designs)?.hessian().map(Some)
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
            self.likelihood_rows(block_states, 1)?.derivatives(&designs)?.hessian_along(u).map(Some)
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
            let loss = self.likelihood_rows(block_states, 2)?.derivatives(&designs)?;
            loss.hessian_along_both(u, v).map(Some)
        }
    };
}
pub(crate) use joint_hessian_hooks;

/// The hooks of a family's `jeffreys_information`: the matrix, its derivatives along one and
/// two directions, and those along every coefficient, each from one walk over the rows.
/// [`jeffreys_information_forms`] implements the traits that two of them hand out.
macro_rules! jeffreys_information_hooks {
    () => {
        fn joint_jeffreys_information_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
        ) -> Result<Option<Array2<f64>>, String> {
            self.jeffreys_information(block_states, specs, 0)?.hessian().map(Some)
        }

        fn joint_jeffreys_information_directional_derivative_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            u: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            self.jeffreys_information(block_states, specs, 1)?.hessian_along(u).map(Some)
        }

        fn joint_jeffreys_information_trace_slope_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            weight: &Array2<f64>,
        ) -> Result<Option<Array1<f64>>, String> {
            self.jeffreys_information(block_states, specs, 1)?.trace_slope(weight).map(Some)
        }

        fn joint_jeffreys_information_second_directional_derivative_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            u: &Array1<f64>,
            v: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            self.jeffreys_information(block_states, specs, 2)?.hessian_along_both(u, v).map(Some)
        }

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
                self.jeffreys_information(block_states, specs, 3)?.along_each(&[u, v]).map(Some)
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
