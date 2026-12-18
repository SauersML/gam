//! Problems and criteria in closed form, and the bridges and stall reports that the tests of the
//! outer search put them through.

use super::*;
use crate::estimate::outer_eval_capture::{
    InnerResidualCharge, InnerResidualSource, RhoGradientParts, record_certificate_inner_residual,
    record_certificate_parts,
};

/// A problem with an exact gradient and, if `curvature` is, an exact Hessian.
pub(crate) fn analytic(n_params: usize, curvature: Derivative) -> OuterProblem {
    OuterProblem::new(n_params).with_gradient(Derivative::Analytic).with_hessian(curvature)
}

/// The box `[−edge, edge]` for every coordinate.
pub(crate) fn cube(n_params: usize, edge: f64) -> OuterConfig {
    let face = Array1::from_elem(n_params, edge);
    OuterConfig { model_domain_bounds: Some((-&face, face)), ..OuterConfig::default() }
}

/// What a criterion says of the data it is formed from.
pub(crate) fn sized(n_obs: usize, p_coefficients: usize) -> OuterProblemSize {
    OuterProblemSize {
        n_obs: Some(n_obs),
        p_coefficients: Some(p_coefficients),
        information_count: None,
    }
}

/// What a criterion says at one point: its value, its gradient and, where it has one, its Hessian.
pub(crate) fn evaluation(
    cost: f64,
    gradient: Array1<f64>,
    hessian: Option<Array2<f64>>,
) -> OuterEval {
    OuterEval { cost, gradient, hessian, inner_beta_hint: None }
}

/// The parts of a gradient whose entries are each one term, the energy of a penalty of rank one.
pub(crate) fn penalty_parts(gradient: &Array1<f64>) -> Vec<RhoGradientParts> {
    let part = |(index, &slope): (usize, &f64)| RhoGradientParts {
        index,
        lambda: 1.0,
        block_quadratic: 0.0,
        rank: 1,
        penalty_share: None,
        dim: 1,
        fixed_beta: slope,
        logdet_h: 0.0,
        frozen_logdet_h: 0.0,
        mode_response_logdet_h: 0.0,
        logdet_s: 0.0,
        total: slope,
    };
    gradient.iter().enumerate().map(part).collect()
}

/// An inner solve that stopped where the value is `energy` off.
pub(crate) fn inner_error(energy: f64) -> InnerResidualCharge {
    InnerResidualCharge { energy, source: InnerResidualSource::NormalEquations }
}

/// Publish what a REML evaluation says of itself beside its answer: the terms of its gradient, and
/// the error its inner solve leaves in the value.
pub(crate) fn publish(told: &OuterEval, energy: f64) {
    record_certificate_parts(&penalty_parts(&told.gradient));
    record_certificate_inner_residual(inner_error(energy));
}

/// A criterion given by one formula. The search is told of it what it asks for and nothing more.
/// Every request is kept, and every point a search ended at.
pub(crate) struct ClosedForm<F> {
    capability: OuterCapability,
    formula: F,
    published: fn(&OuterEval),
    rank: Option<fn(&Array1<f64>) -> CriterionRank>,
    pub(crate) asked: Vec<(OuterEvalOrder, Array1<f64>)>,
    pub(crate) installed: Vec<Array1<f64>>,
    /// The inner coefficients in place now, and those at the first request.
    pub(crate) mode: Option<Array1<f64>>,
    pub(crate) began_from: Option<Array1<f64>>,
}

impl OuterProblem {
    pub(crate) fn closed_form<F>(&self, formula: F) -> ClosedForm<F>
    where
        F: FnMut(&Array1<f64>) -> Result<OuterEval, EstimationError>,
    {
        ClosedForm {
            capability: self.capability(),
            formula,
            published: |_| {},
            rank: None,
            asked: Vec::new(),
            installed: Vec::new(),
            mode: None,
            began_from: None,
        }
    }
}

impl<F> ClosedForm<F>
where
    F: FnMut(&Array1<f64>) -> Result<OuterEval, EstimationError>,
{
    /// What every evaluation with a derivative publishes beside its answer.
    pub(crate) fn publishing(self, published: fn(&OuterEval)) -> Self {
        Self { published, ..self }
    }

    /// The rank the criterion keeps at a point, which it tells of its last evaluation.
    pub(crate) fn ranked(self, rank: fn(&Array1<f64>) -> CriterionRank) -> Self {
        Self { rank: Some(rank), ..self }
    }

    /// The certificate's verdict on a search that claims to have converged at `rho`, and the
    /// search's result as the certificate leaves it.
    pub(crate) fn certified_at(
        &mut self,
        config: &OuterConfig,
        rho: Array1<f64>,
    ) -> (Result<OuterCriterionCertificate, EstimationError>, OuterResult) {
        let value = (self.formula)(&rho).expect("the claimed point has a value").cost;
        let mut claim = OuterResult::new(rho, value, 1, true, plan(&self.capability));
        let verdict = certify_outer_optimality(self, config, "a claimed optimum", &mut claim);
        (verdict, claim)
    }

    /// The orders of the requests that asked for a derivative.
    pub(crate) fn derivatives_asked(&self) -> Vec<OuterEvalOrder> {
        let orders = self.asked.iter().map(|(order, _)| *order);
        orders.filter(|order| *order != OuterEvalOrder::Value).collect()
    }
}

impl<F> OuterObjective for ClosedForm<F>
where
    F: FnMut(&Array1<f64>) -> Result<OuterEval, EstimationError>,
{
    fn capability(&self) -> OuterCapability {
        self.capability.clone()
    }

    fn eval_cost(&mut self, rho: &Array1<f64>) -> Result<f64, EstimationError> {
        self.eval_with_order(rho, OuterEvalOrder::Value).map(|told| told.cost)
    }

    fn eval(&mut self, rho: &Array1<f64>) -> Result<OuterEval, EstimationError> {
        self.eval_with_order(rho, OuterEvalOrder::ValueGradientHessian)
    }

    fn eval_with_order(
        &mut self,
        rho: &Array1<f64>,
        order: OuterEvalOrder,
    ) -> Result<OuterEval, EstimationError> {
        if self.asked.is_empty() {
            self.began_from = self.mode.clone();
        }
        self.asked.push((order, rho.clone()));
        let told = (self.formula)(rho)?;
        if order != OuterEvalOrder::Value {
            (self.published)(&told);
        }
        Ok(match order {
            OuterEvalOrder::Value => OuterEval::value_only(told.cost, rho.len(), None),
            OuterEvalOrder::ValueAndGradient => OuterEval { hessian: None, ..told },
            OuterEvalOrder::ValueGradientHessian => told,
        })
    }

    fn finalize_outer_result(
        &mut self,
        rho: &Array1<f64>,
        plan: &OuterPlan,
    ) -> Result<(), EstimationError> {
        self.installed.push(rho.clone());
        let order = match plan.solver {
            Solver::Bfgs => OuterEvalOrder::ValueAndGradient,
            Solver::Arc => OuterEvalOrder::ValueGradientHessian,
        };
        self.eval_with_order(rho, order).map(drop)
    }

    fn criterion_rank(&self) -> Option<CriterionRank> {
        let (_, latest) = self.asked.last()?;
        self.rank.map(|rank| rank(latest))
    }

    fn reset(&mut self) {
        self.mode = None;
    }

    fn seed_inner_state(&mut self, beta: &Array1<f64>) -> Result<SeedOutcome, EstimationError> {
        self.mode = Some(beta.clone());
        Ok(SeedOutcome::Installed)
    }
}

/// The bridge a line search walks on, with nothing installed.
pub(crate) fn first_order_bridge(
    obj: &mut dyn OuterObjective,
    n_params: usize,
) -> OuterFirstOrderBridge<'_> {
    OuterFirstOrderBridge {
        obj,
        layout: OuterThetaLayout::new(n_params, 0),
        inner_progress: None,
        first_order_evals: 0,
        last_value_grad_rho: None,
        value_probe_cache: Vec::new(),
        cost_stall: None,
        cost_stall_bounds: None,
        accepted_steps: Arc::default(),
        pending_first_order: Vec::new(),
        incumbent: None,
        stratum_rank: None,
        stratum_probe: None,
    }
}

/// The bridge the trust region walks on, with nothing installed.
pub(crate) fn second_order_bridge(
    obj: &mut dyn OuterObjective,
    n_params: usize,
) -> OuterSecondOrderBridge<'_> {
    OuterSecondOrderBridge {
        obj,
        layout: OuterThetaLayout::new(n_params, 0),
        hessian_source: HessianSource::Analytic,
        eval_count: 0,
        inner_progress: None,
        last_value_grad_rho: None,
        cost_stall: None,
        cost_stall_bounds: None,
        curvature_stationary_resolution: None,
        accepted_trials: AcceptedTrialGate::new(Arc::default()),
        decrement_verdict_config: None,
    }
}

/// The trust region's bridge with a stall guard that claims by `config`, in the box `bounds`; the
/// ledger its trials are reported to; and what the guard would end the search with.
pub(crate) fn guarded_bridge<'a>(
    obj: &'a mut dyn OuterObjective,
    config: &OuterConfig,
    bounds: (Array1<f64>, Array1<f64>),
) -> (OuterSecondOrderBridge<'a>, Arc<AcceptedStepLedger>, Arc<Mutex<Option<CostStallExit>>>) {
    let ledger: Arc<AcceptedStepLedger> = Arc::default();
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::default();
    let bridge = OuterSecondOrderBridge {
        cost_stall: Some(CostStallGuard::new(config, Arc::clone(&exit))),
        accepted_trials: AcceptedTrialGate::new(Arc::clone(&ledger)),
        ..second_order_bridge(obj, bounds.0.len())
    };
    (OuterSecondOrderBridge { cost_stall_bounds: Some(bounds), ..bridge }, ledger, exit)
}

/// Report the trial just evaluated as accepted, as [`OuterAcceptObserver`] does (#3017), by a step
/// whose model predicted no decrease (#3018).
pub(crate) fn report_accepted_trial_3017(ledger: &AcceptedStepLedger, iter: usize) {
    ledger.push(AcceptedOuterStep {
        iter,
        step_norm: 0.0,
        actual_decrease: 0.0,
        predicted_decrease: 0.0,
    });
}

/// Evaluate `x` and settle it as an accepted iterate, in the order the trust region does it
/// (#3017): the evaluation, the report, and the stop, if there is one, in place of the sample.
pub(crate) fn eval_accepted_hessian_3017(
    bridge: &mut OuterSecondOrderBridge<'_>,
    ledger: &AcceptedStepLedger,
    x: &Array1<f64>,
    iter: usize,
) -> Result<SecondOrderSample, ObjectiveEvalError> {
    let sample = SecondOrderObjective::eval_hessian(bridge, x)?;
    report_accepted_trial_3017(ledger, iter);
    bridge.settle_pending_trial().map_or(Ok(sample), Err)
}

/// The search's inner progress before any solve has converged.
pub(crate) fn terminal_fidelity_feedback() -> InnerProgressFeedback {
    InnerProgressFeedback {
        accepted_iter: Arc::new(AtomicUsize::new(0)),
        last_iters: Arc::new(AtomicUsize::new(3)),
        last_converged: Arc::new(AtomicBool::new(false)),
    }
}

/// A configuration whose certificate band is `band`: a stall is claimed at a projected gradient
/// below it (#2817).
pub(crate) fn claim_band_config(band: f64) -> OuterConfig {
    OuterConfig { tolerance: band, ..OuterConfig::default() }
}

/// A step whose model predicted no decrease. Without a measured one it is a stalled step, and a
/// refused trial it proposed stalls too (#3018).
pub(crate) const NO_MODEL_DECREASE: f64 = 0.0;

/// A step whose model still promises a decrease far past the resolution of the values: the solver
/// is adapting its step, and a refused trial it proposed reaches no verdict (#3018).
pub(crate) const ADAPTING_DECREASE: f64 = 1.0;
