"""One convergence-fuzz rep in a fresh process: one fit of one seeded case.

Usage: python -m convergence_fuzz.worker KIND CASE FAMILY N SEED   (``bench/`` on the path)

``KIND`` names the generator of the case: ``additive`` (``additive.py``), ``terms``
(``terms.py``) or ``families`` (``families.py``). Prints exactly one ``RESULT {json}``
line on stdout. The driver (``run.py``) launches it through ``isolated.run_isolated``
with only ``bench/`` on ``PYTHONPATH``, so the installed gamfit wheel is imported rather
than the source tree's ``./gamfit``.

An ``additive`` rep fits its model twice, the other kinds once:

``fit``
    the default fit of the drawn training table;
``refit``
    the same model on the same rows after a row permutation and a positive
    affine map ``x -> a x + b`` of every covariate. A B-spline basis on the
    data range with data-driven knots is equivariant under both, and a
    derivative penalty only rescales, so the refit's REML/LAML optimum is the
    same function with the same criterion value. The refit starts the outer
    search from the engine's own seed for the rescaled problem; a criterion
    that differs beyond the certificate's tolerance means one of the two
    searches stopped short of the optimum or the optimum is not unique.

Every phase that raises is recorded with its exception type and message; the
rep never retries or relaxes anything.
"""

from __future__ import annotations

import importlib
import json
import resource
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any

import numpy as np

from convergence_fuzz import additive, families, terms

INTERVAL_LEVEL = 0.95
# Interval finiteness is checked on this many held-out rows.
INTERVAL_ROWS = 500
REFIT_SEED_OFFSET = 7_919
# How many standard errors below eta its interval can reach: more than the normal
# quantile, because few rows are priced with a Student quantile.
INTERVAL_REACH = 5.0
# Families whose default prediction, the posterior mean E[exp(eta) | data],
# can exceed the float64 range with every input finite.
LOG_LINK_FAMILIES = ("poisson",)
LOG_DBL_MAX = float(np.log(np.finfo(np.float64).max))


def _cpu() -> float:
    return time.process_time()


def _summary_fields(model: Any) -> dict[str, Any]:
    summ = model.summary()
    conv = summ.convergence
    out: dict[str, Any] = {
        "reml_score": summ.reml_score,
        "raw_reml_score": summ.raw_reml_score,
        "reml_score_unavailable": summ.reml_score_unavailable,
        "edf": summ.edf_total,
        "lambdas": [float(v) for v in summ.lambdas],
        "convergence": json.loads(json.dumps(conv, default=str)),
        "certified": None if conv is None else bool(conv.get("certified")),
        "scale": None if summ.scale is None else float(summ.scale),
        "notes": list(summ.notes),
    }
    return out


def _overflows_exactly(
    model: Any, test: dict[str, np.ndarray], pred: np.ndarray
) -> bool:
    """Whether every non-finite log-link posterior mean is the correctly
    rounded value of a number beyond float64.

    Under the conditional Gaussian posterior of ``eta`` the log-link posterior
    mean is exactly ``exp(eta + Var(eta) / 2)``. Both pieces come from the
    fit's own affine design and conditional covariance, the same pair the
    engine prices the prediction from, so a far extrapolation whose exact
    value is past ``DBL_MAX`` must round to ``+inf``; anything else that is
    non-finite is a defect.
    """
    bad = ~np.isfinite(pred)
    if not np.all(np.isposinf(pred[bad])):
        return False
    design = model.design_matrix({k: v[bad] for k, v in test.items()})
    if design.covariance_conditional is None or design.posterior_center is None:
        return False
    eta = design.offset + design.matrix @ design.posterior_center
    var = np.einsum(
        "ij,jk,ik->i",
        design.eta_gradient,
        design.covariance_conditional,
        design.eta_gradient,
    )
    return bool(np.all(eta + 0.5 * var > LOG_DBL_MAX))


def _interval_faults(iv: dict[str, Any], link: str, unit: bool) -> list[str]:
    """What is wrong with the rows of a response interval (``unit``: a mean in [0, 1]).

    The mean of an ``inverse`` or ``inverse_squared`` link has no upper bound where the
    interval of ``eta`` reaches 0, so there, and only there, an upper limit of ``+inf`` is
    right. For these links the mean must also lie in its own interval.
    """
    lo, hi, mean, eta, se = (
        np.asarray(iv[name], dtype=float)
        for name in (
            "posterior_mean_lower",
            "posterior_mean_upper",
            "posterior_mean",
            "linear_predictor_plugin",
            "linear_predictor_standard_error",
        )
    )
    inverse = link in ("inverse", "inverse_squared")
    unbounded = inverse & np.isposinf(hi) & (eta - INTERVAL_REACH * se <= 0)
    faults = []
    if not np.all(np.isfinite(lo) & (np.isfinite(hi) | unbounded)):
        faults.append("nonfinite:interval")
    if inverse and not np.all((lo <= mean) & (mean <= hi)):
        faults.append("mean_outside_interval")
    if unit and _outside_unit(lo, mean, hi):
        faults.append("outside_unit:interval")
    return faults


def _outside_unit(*means: np.ndarray) -> bool:
    return any(bool(np.any((m < 0) | (m > 1))) for m in means)


def _refit_table(
    train: dict[str, np.ndarray], names: list[str], seed: tuple[int, ...]
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train["y"].size)
    out: dict[str, np.ndarray] = {"y": train["y"][perm]}
    for nm in names:
        a = float(10.0 ** rng.uniform(-1.0, 1.0))
        b = float(rng.normal(0.0, 10.0))
        out[nm] = a * train[nm][perm] + b
    return out


def _head(table: Any, rows: int) -> Any:
    if isinstance(table, dict):
        return {k: v[:rows] for k, v in table.items()}
    return table.iloc[:rows]


def run(kind: str, case: str, family: str, n: int, seed: int) -> dict[str, Any]:
    options: dict[str, Any] = {"family": family}
    out: dict[str, Any] = {}
    if kind == "additive":
        data: Any = additive.draw(int(case), family, n)
        spec = data.spec
        train, test, formula = data.train, data.test, spec.formula
        out |= {
            "p": spec.p,
            "shape_mix": spec.describe(),
            "spec": additive.spec_json(spec),
            "unique_counts": [int(np.unique(train[nm]).size) for nm in spec.names],
        }
    elif kind == "terms":
        data = terms.draw(int(case), n, family, seed)
        train = terms.as_frame(data.train, data.categorical)
        test = terms.as_frame(data.test, data.categorical)
        formula = data.formula
    elif kind == "families":
        data = families.draw(family, n, case, seed)
        train, test, formula = data.train, data.test, families.FORMULA
        options = {"family": families.CASE_BY_LABEL[family].family}
        if data.weights:
            options["weights"] = "w"
    else:
        raise ValueError(f"unknown kind {kind!r}")
    out["formula"] = formula
    # Every binomial and beta mean is a proportion.
    unit = family.startswith(("binomial", "beta"))
    out["faults"] = []
    errors: dict[str, str] = {}
    error_types: dict[str, str] = {}

    def phase(name: str, fn: Callable[[], Any]) -> Any:
        t = _cpu()
        try:
            value = fn()
        except Exception as exc:  # noqa: BLE001 - every raise is a finding
            errors[name] = f"{type(exc).__name__}: {exc}"[:2000]
            errors[f"{name}_traceback"] = traceback.format_exc(limit=6)[-3000:]
            error_types[name] = type(exc).__name__
            return None
        out[f"{name}_cpu_s"] = _cpu() - t
        return value

    gamfit: Any = phase("import", lambda: importlib.import_module("gamfit"))
    if gamfit is not None:
        out["lib_version"] = str(gamfit.__version__)
        model = phase(
            "fit", lambda: gamfit.fit(train, formula, **options)
        )
        if model is not None:
            info = phase("summary", lambda: _summary_fields(model))
            if info is not None:
                out.update(info)
            pred = phase(
                "predict",
                lambda: np.asarray(model.predict(test), dtype=float).reshape(-1),
            )
            if pred is not None:
                out["pred_finite"] = bool(np.all(np.isfinite(pred)))
                if unit and _outside_unit(pred):
                    out["faults"].append("outside_unit:predict")
                if out["pred_finite"]:
                    out["rmse_mu"] = float(np.sqrt(np.mean((pred - data.mu_test) ** 2)))
                elif kind == "additive" and family in LOG_LINK_FAMILIES:
                    exact = phase(
                        "predict_exact",
                        lambda: _overflows_exactly(model, test, pred),
                    )
                    if exact is not None:
                        out["pred_nonfinite_exact"] = exact
            head = _head(test, INTERVAL_ROWS)
            iv = phase(
                "interval",
                lambda: model.predict(
                    head, interval=INTERVAL_LEVEL, return_type="dict"
                ),
            )
            if iv is not None:
                lo = np.asarray(iv["posterior_mean_lower"], dtype=float)
                hi = np.asarray(iv["posterior_mean_upper"], dtype=float)
                link = families.CASE_BY_LABEL[family].link if kind == "families" else ""
                out["faults"] += _interval_faults(iv, link, unit)
                if "nonfinite:interval" not in out["faults"]:
                    mu = data.mu_test[: lo.size]
                    out["coverage"] = float(np.mean((mu >= lo) & (mu <= hi)))
        if kind == "additive":
            refit_train = _refit_table(
                train, spec.names, (additive.ROOT_SEED, int(case), n, REFIT_SEED_OFFSET)
            )
            refit = phase(
                "refit", lambda: gamfit.fit(refit_train, spec.formula, family=family)
            )
            if refit is not None:
                rinfo = phase("refit_summary", lambda: _summary_fields(refit))
                if rinfo is not None:
                    out["refit"] = rinfo
    usage = resource.getrusage(resource.RUSAGE_SELF)
    out["peak_rss_mb"] = usage.ru_maxrss / 1024.0
    out["cpu_user_s"] = usage.ru_utime
    out["status"] = "error" if errors else "ok"
    if errors:
        out["errors"] = errors
        out["error_types"] = error_types
    return out


def _finite_json(value: Any) -> Any:
    """NaN/Inf become the string they are: JSON has none, and a silent
    ``null`` would hide a non-finite certificate field from the triage."""
    if isinstance(value, float) and not np.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    return value


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    kind, case, family, n, seed = argv
    out = run(kind, case, family, int(n), int(seed))
    print("RESULT " + json.dumps(_finite_json(out), default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
