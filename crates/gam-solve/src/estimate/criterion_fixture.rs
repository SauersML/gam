//! A small fit whose smoothing criterion a test reads, and the check that the gradient of a
//! criterion is the slope of its value and its Hessian the slope of its gradient.

use super::*;
use crate::rho_optimizer::OuterEvalOrder;
use faer::sparse::{SparseColMat, Triplet};
use gam_problem::EvalMode;

#[derive(Clone)]
pub(crate) struct CriterionFixture {
    pub x: Array2<f64>,
    /// Whether the solver gets the design as a sparse matrix.
    pub sparse: bool,
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub offset: Array1<f64>,
    /// Each penalty with the number of directions it leaves free in its block.
    pub penalties: Vec<(PenaltySpec, usize)>,
    pub constraints: Option<crate::pirls::LinearInequalityConstraints>,
    pub config: RemlConfig,
}

impl CriterionFixture {
    /// Rows of weight one without an offset, solved to `1e-10`.
    pub fn new(
        x: Array2<f64>,
        y: Array1<f64>,
        penalties: Vec<(BlockwisePenalty, usize)>,
        likelihood: LikelihoodSpec,
    ) -> Self {
        let n = y.len();
        let penalties = penalties
            .into_iter()
            .map(|(penalty, free)| (PenaltySpec::from_blockwise(penalty), free))
            .collect();
        let likelihood = GlmLikelihoodSpec::canonical(likelihood);
        Self {
            x,
            sparse: false,
            y,
            weights: Array1::ones(n),
            offset: Array1::zeros(n),
            penalties,
            constraints: None,
            config: RemlConfig::external(likelihood, 1e-10, false),
        }
    }

    pub fn canonical_penalties(&self) -> Vec<CanonicalPenalty> {
        let (specs, free): (Vec<_>, Vec<_>) = self.penalties.iter().cloned().unzip();
        gam_terms::construction::canonicalize_penalty_specs(&specs, &free, self.x.ncols(), "test")
            .expect("penalties on the columns of the design")
            .0
    }

    fn design(&self) -> DesignMatrix {
        if !self.sparse {
            return self.x.clone().into();
        }
        let filled = self.x.indexed_iter().filter(|&(_, &value)| value != 0.0);
        let filled: Vec<_> = filled.map(|((i, j), &value)| Triplet::new(i, j, value)).collect();
        SparseColMat::try_new_from_triplets(self.x.nrows(), self.x.ncols(), &filled)
            .expect("a sparse matrix")
            .into()
    }

    /// The criterion, which has solved nothing yet.
    pub fn state(&self) -> RemlState<'_> {
        let mut state = RemlState::newwith_offset(
            self.y.view(),
            self.design(),
            self.weights.view(),
            self.offset.view(),
            self.canonical_penalties(),
            self.x.ncols(),
            &self.config,
            Some(self.penalties.iter().map(|&(_, free)| free).collect()),
            self.constraints.clone(),
        )
        .expect("a design with its penalties");
        let link = &self.config.link_kind;
        state.set_link_states(link.mixture_state().cloned(), link.beta_logistic_state().copied());
        state.set_likelihood_parameters(&self.config.likelihood);
        state
    }
}

fn length<'a>(values: impl IntoIterator<Item = &'a f64>) -> f64 {
    values.into_iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// A point of a criterion at which its derivatives are held against central differences.
pub(crate) struct Probe {
    pub name: String,
    pub fit: CriterionFixture,
    /// The likelihood at the coordinates behind the strengths, if the search moves it too.
    pub searched: Option<fn(&[f64]) -> LikelihoodSpec>,
    /// The logarithms of the strengths, then the coordinates of the likelihood.
    pub at: Vec<f64>,
    /// The step in the value, and how far the gradient may be off relative to its length plus one.
    pub gradient: (f64, f64),
    /// The step in the gradient, and how far the Hessian may be off relative to its length.
    pub hessian: Option<(f64, f64)>,
}

impl Probe {
    /// The strengths are read on `held`: where a skewed direction is integrated, the first point
    /// read chooses the nodes and all others keep them (#2748). A state for each point would be a
    /// criterion for each point. Another likelihood needs a state of its own.
    fn read(
        &self,
        held: &RemlState<'_>,
        at: &[f64],
        mode: EvalMode,
    ) -> (f64, Array1<f64>, Option<Array2<f64>>) {
        let (rho, shape) = at.split_at(self.fit.penalties.len());
        let rho = Array1::from(rho.to_vec());
        let Some(searched) = self.searched else {
            let order = match mode {
                EvalMode::ValueOnly => OuterEvalOrder::Value,
                EvalMode::ValueAndGradient => OuterEvalOrder::ValueAndGradient,
                EvalMode::ValueGradientHessian => OuterEvalOrder::ValueGradientHessian,
            };
            let read = held.compute_outer_eval_with_order(&rho, order).expect("the criterion");
            return (read.cost, read.gradient, read.hessian);
        };
        let mut fit = self.fit.clone();
        let likelihood = GlmLikelihoodSpec::canonical(searched(shape));
        fit.config = RemlConfig::external(likelihood, 1e-10, false);
        let read = fit.state().evaluate_unified_with_link_ext(&rho, mode).expect("the criterion");
        (read.cost, read.gradient.unwrap_or_default(), read.hessian)
    }

    /// The strengths and the coordinates of the likelihood are judged apart, and so are the blocks
    /// of the Hessian: along the shape of a link it is so steep that an error in the rest would not
    /// show.
    pub fn check(&self) {
        let (name, at, dim) = (&self.name, &self.at, self.at.len());
        let held = self.fit.state();
        let beside = |axis: usize, step: f64, mode| {
            let mut at = at.clone();
            at[axis] += step;
            self.read(&held, &at, mode)
        };
        let strengths = self.fit.penalties.len();
        let blocks = [0..strengths, strengths..dim].into_iter().filter(|block| !block.is_empty());
        let blocks: Vec<_> = blocks.collect();

        let mode = match self.hessian {
            Some(_) => EvalMode::ValueGradientHessian,
            None => EvalMode::ValueAndGradient,
        };
        let (_, gradient, hessian) = self.read(&held, at, mode);
        assert_eq!(gradient.len(), dim, "{name}: a coordinate has no slope");
        let (step, bar) = self.gradient;
        let slopes = Array1::from_shape_fn(dim, |axis| {
            let cost = |step| beside(axis, step, EvalMode::ValueOnly).0;
            (cost(step) - cost(-step)) / (2.0 * step)
        });
        for block in &blocks {
            let slopes = slopes.slice(s![block.clone()]);
            let off = length(&(&gradient.slice(s![block.clone()]) - &slopes));
            assert!(
                off < bar * (1.0 + length(&slopes)),
                "{name} at {at:?}: the gradient {gradient} is off by {off:e} from {slopes}"
            );
        }

        let Some((step, bar)) = self.hessian else { return };
        let hessian = hessian.expect("the Hessian that was asked for");
        assert_eq!(hessian.dim(), (dim, dim), "{name}: a coordinate has no curvature");
        let mut bends = Array2::<f64>::zeros((dim, dim));
        for axis in 0..dim {
            let slope = |step| beside(axis, step, EvalMode::ValueAndGradient).1;
            bends.column_mut(axis).assign(&((slope(step) - slope(-step)) / (2.0 * step)));
        }
        let bends = 0.5 * (&bends + &bends.t());
        for rows in &blocks {
            for columns in &blocks {
                let bends = bends.slice(s![rows.clone(), columns.clone()]);
                let off = length(&(&hessian.slice(s![rows.clone(), columns.clone()]) - &bends));
                assert!(
                    off < bar * length(&bends),
                    "{name} at {at:?}: the Hessian\n{hessian} is off by {off:e} from\n{bends}"
                );
            }
        }
    }
}
