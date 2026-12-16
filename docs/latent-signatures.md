# Joint latent signatures: mathematical target

This is the target of [gam#2961](https://github.com/SauersML/gam/issues/2961): one
latent state behind a person's diagnoses, measurements and genetic scores. It is not
built. [event-history.md](event-history.md) documents the model that is, an
exponential-of-linear Gaussian state behind the diagnoses. An earlier partial
implementation is in the history at `8e9e48c499^:crates/gam-event-history/src/joint/`.

## State, events, and a positive decoder

Let `x_i(t)` be a shared K-dimensional state, `g_i` a vector of genetic scores,
`c_i` baseline context, and `H_i(t-)` the event history. Use

```text
dx_i = Kappa [B(t,c_i) g_i + u(t,c_i) - x_i] dt
       + L dW_i + sum_d J_d(x_i(t-),c_i) dN_id(t).

R_d(x,c) = pi_d0(c) + sum_k pi_dk(c) softplus(x_k),
pi_dk >= 0, sum_{k=0}^K pi_dk = 1, pi_d0 > 0.

lambda_id(t) = Y_id(t) exp(eta0_d(t,c_i)) R_d(x_i(t-),c_i) / M_d(t,c_i).
```

The decoder is a positive sum of signature contributions. Softplus gives
nonnegative activity with linear growth. A positive background channel keeps
the rate defined when signature activity is small. Loading weights describe
how signatures contribute to marks; genetic coefficients shape the common
trajectory. They have different roles and need separate identifiability checks.

Use positive mean-reversion rates and bounded jump functions. Over a finite
follow-up with bounded baseline predictors, rates then grow at most linearly
in the state. Exponential activity combined with positive recurrent jumps would
require additional non-explosion conditions and is not this specification.

Event jumps are predictable state transitions following an observed event;
that event's intensity uses the state before its jump. Once-only and terminal
marks retain their risk-set semantics. The default jump prior concentrates
around zero. A disease-associated transition is a statistical association;
it does not identify an intervention effect.

Fix diffusion scales or impose an equivalent state-scale constraint. Otherwise
measurement slopes, genetic effects, and decoder coordinates can exchange
scale. Permutations remain a reporting gauge. Nearly coincident signatures
must be reported with their joint uncertainty, not as distinct discoveries.

## Observation channels and missing values

Measurements are observations of the common state. Each channel declares its
support and likelihood:

* continuous laboratories: Student-t location `alpha_j(t,c) + h_j' x`,
  positive scale, and degrees of freedom greater than two;
* binary responses: probit likelihood;
* ordered survey responses: cumulative probit with ordered thresholds;
* counts: negative-binomial likelihood with an appropriate exposure offset.

These are defaults to evaluate against channel-specific residual diagnostics.
The model must not silently turn an unsupported channel into a Gaussian one.

An unobserved measurement contributes its integrated likelihood, which is one.
It is not replaced by a single imputed value. Missing genetic scores require
an explicit joint baseline distribution for those scores, conditional on the
declared reference context. Future measurements and states are integrated in
the same predictive distribution.

Measurement times need an observation contract. Exogenous scheduled visits may
be conditioned on. Informative visits require a jointly modeled visit process.
Nonattendance, an unmeasured channel at a visit, and a recorded negative answer
are different observations. Missingness assumptions cannot be identified or
validated solely from the missing values themselves.

## Reference population and entry

A reference object declares the origin, supported horizon, baseline covariate
and genetic distribution, initial state law, and ascertainment/eligibility law.
It also declares the conditioning variables indexing each normalization.

```text
M_d(t,c) = E_reference[R_d(x(t-),c) | Y_d(t)=1, c].
```

This expectation is taken under the model's complete reference evolution,
including other diseases, their state jumps, measurements when they affect
ascertainment, and mortality. With learned disease jumps, a killed no-event
filter that omits other diagnoses is insufficient: prior diseases affect
subsequent state dynamics. The reference solver must retain that information.

The conditional mean intensity among the specified risk set is
`exp(eta0_d(t,c))`. For one first-occurrence disease without death this implies
`S(t|c)=exp(-integral exp(eta0_d(s,c)) ds)`. With competing mortality, cause-specific
hazard and cumulative incidence remain different quantities.

Entry at a late age conditions this same law on survival, eligibility, and the
records actually observed before entry. A known disease-free interval is not
equivalent to an interval with no available records. Unknown pre-entry event
paths are integrated out. Neither a fresh stationary draw at a late age nor
invented event-free exposure represents that conditioning.

## One estimation objective

The objective is the integrated likelihood of events, measurements, observation
times when modeled, and entry/ascertainment, under the joint law above and its
declared parameter priors. Its derivative includes the derivative of the
reference evolution. A frozen-normalizer score is a different estimating
procedure and must not substitute for this derivative.

The fitting implementation must follow `SPEC.md`: REML/LAML must learn
function-level penalty strengths; global posterior means must be the default
reporting target; and a fit object requires converged optimization. General
outer optimization belongs in the existing `opt` dependency. A quadratic
coefficient representation of a function penalty is permitted only with its
equivalence established: for a declared function `f = B beta`, measure `W`,
and linear function operator `L`,

```text
||L f||_W^2 = beta' (L B)' W (L B) beta.
```

This identity does not justify an arbitrary identity ridge on nonlinear
decoder logits, rate coordinates, or an intercept. Nonlinear function priors
also need their normalization and coordinate Jacobians in any evidence
calculation; substituting a Gaussian penalty determinant would change the
objective.

## Acceptance requirements

The implementation is complete only when the following agree:

1. Analytic special cases, the evaluated likelihood, and its derivatives.
2. Reference evolution at fixed parameters under independent refinements.
3. Fitting, saved model restoration, history filtering, and forecasting.
4. Observation/entry conditioning with fully observed and missing channels.
5. Structure comparisons and the objective that their evidence names.
6. Runtime, peak memory, and forecast error at increasing K and cohort size.

Calibration is an empirical property as well as a model property. Assess it on
held-out subjects, calendar periods, and relevant populations, with censoring
and competing risks handled consistently. Numerical agreement establishes none
of those external calibration results by itself.
