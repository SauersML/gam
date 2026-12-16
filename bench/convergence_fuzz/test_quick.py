"""Regression gate for the convergence fuzzer.

``test_quick_plan_has_no_failures`` runs the real ``quick`` plan end to end, each rep in
its own isolated worker, and requires zero failures of any kind. The other tests pin the
generators and the classifier on hand-built records, so a triage that stopped recognising
a failure would fail here rather than quietly passing the gate.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .additive import FAMILIES, case_spec, draw
from .families import CASES, FAMILY_LABELS, REGIMES
from .families import draw as draw_family
from .run import FIXTURES, N_GRID, PLANS, QUICK_TERM_CASES
from .terms import KINDS, case_terms
from .triage import failure_causes

BENCH_DIR = Path(__file__).resolve().parent.parent


def test_quick_plan_has_no_failures(tmp_path: Path) -> None:
    out = tmp_path / "quick"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "convergence_fuzz.run",
            "quick",
            "--out",
            str(out),
            "--quiet",
        ],
        cwd=BENCH_DIR,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    records = [
        json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()
    ]
    assert len(records) == len(PLANS["quick"]())
    failed = {
        " ".join(map(str, (r["kind"], r["case"], r["family"], r["n"], r["seed"]))): [r["causes"], r.get("errors")]
        for r in records
        if r["causes"]
    }
    assert not failed, json.dumps(failed, indent=2)


def test_quick_plan_covers_every_term_kind_and_family() -> None:
    covered = {t.kind for case in QUICK_TERM_CASES for t in case_terms(case)}
    assert covered == set(KINDS), sorted(set(KINDS) - covered)
    assert {r.family for r in PLANS["quick"]() if r.kind == "families"} == set(FAMILY_LABELS)


def test_every_family_draw_is_finite_and_in_support() -> None:
    for case in CASES:
        for regime in REGIMES:
            data = draw_family(case.label, 50, regime, 0)
            y = data.train["y"]
            assert np.all(np.isfinite(y)), (case.label, regime)
            assert np.all(np.isfinite(data.mu_test)), (case.label, regime)
            kind = case.kind.split(":")[0]
            if kind in ("gamma", "invgauss"):
                assert np.all(y > 0), (case.label, regime)
            elif kind in ("poisson", "negbin", "tweedie"):
                assert np.all(y >= 0), (case.label, regime)
            elif kind == "beta":
                assert np.all((y > 0) & (y < 1)), (case.label, regime)
            elif kind == "binomial":
                assert np.all((y >= 0) & (y <= 1)), (case.label, regime)
                assert np.all(data.train["w"] >= 1), (case.label, regime)


def test_quick_plan_carries_every_fixture() -> None:
    quick = PLANS["quick"]()
    for cause, rep in FIXTURES.items():
        assert rep in quick, cause


def test_additive_plan_covers_every_size_and_width() -> None:
    reps = PLANS["additive"]()
    assert {r.family for r in reps} == set(FAMILIES)
    assert {r.n for r in reps} == set(N_GRID)
    for n in N_GRID:
        assert {case_spec(int(r.case)).p for r in reps if r.n == n} == set(range(1, 9)), n


def test_draw_is_seeded() -> None:
    a = draw(3, "poisson", 100)
    b = draw(3, "poisson", 100)
    for name in a.train:
        assert (a.train[name] == b.train[name]).all()


def _certified(score: float) -> dict[str, Any]:
    return {
        "reml_score": score,
        "certified": True,
        "convergence": {"certified": True, "outer": {"kind": "stationary"}},
    }


def test_triage_labels() -> None:
    assert failure_causes({"status": "timeout"}) == ["hang"]
    assert failure_causes({"status": "crash"}) == ["crash"]
    raised = failure_causes(
        {"kind": "additive", "status": "error", "errors": {"fit": "ValueError: rank 3 of 12"}}
    )
    assert raised == ["raise:fit:ValueError: rank # of #"]
    ok = {"kind": "additive", "status": "ok", **_certified(10.0), "refit": _certified(10.0)}
    assert failure_causes(ok) == []
    worse = {"kind": "additive", "status": "ok", **_certified(10.5), "refit": _certified(10.0)}
    assert failure_causes(worse) == ["reml_mismatch:fit_worse"]
    uncert = {
        "kind": "additive",
        "status": "ok",
        **_certified(10.0),
        "certified": False,
        "refit": _certified(10.0),
    }
    assert failure_causes(uncert)[0].startswith("uncertified:fit:")
    nonfinite = {
        "kind": "additive",
        "status": "ok",
        **_certified(10.0),
        "refit": _certified(10.0),
        "pred_finite": False,
    }
    assert failure_causes(nonfinite) == ["nonfinite:predict"]
    unresolved = {**nonfinite, "pred_nonfinite_exact": False}
    assert failure_causes(unresolved) == ["nonfinite:predict"]
    overflow = {**nonfinite, "pred_nonfinite_exact": True}
    assert failure_causes(overflow) == []
    band = {**ok, "faults": ["nonfinite:interval"]}
    assert failure_causes(band) == ["nonfinite:interval"]


def test_an_upper_limit_is_infinite_only_where_eta_reaches_zero() -> None:
    from .worker import _interval_faults

    def faults(link: str, unit: bool = False, **change: float) -> list[str]:
        # eta = 1 +- 0.2, its interval far from 0
        row = {
            "posterior_mean_lower": 0.7,
            "posterior_mean_upper": 1.6,
            "posterior_mean": 1.04,
            "linear_predictor_plugin": 1.0,
            "linear_predictor_standard_error": 0.2,
        } | change
        return _interval_faults({k: np.array([v]) for k, v in row.items()}, link, unit)

    inf, nan = float("inf"), float("nan")
    near = {"posterior_mean_upper": inf, "linear_predictor_standard_error": 0.6}
    for link in ("inverse", "inverse_squared"):
        assert faults(link) == []
        assert faults(link, **near) == []
        assert faults(link, posterior_mean_upper=inf, linear_predictor_standard_error=0.1) == ["nonfinite:interval"]
        assert faults(link, **near | {"posterior_mean_lower": -inf}) == ["nonfinite:interval"]
        assert "nonfinite:interval" in faults(link, **near | {"posterior_mean_upper": nan})
        assert faults(link, posterior_mean=1.7) == ["mean_outside_interval"]
    assert faults("log", **near) == ["nonfinite:interval"]
    proportion = {"posterior_mean_lower": 0.7, "posterior_mean": 0.9, "posterior_mean_upper": 1.0}
    assert faults("log", unit=True, **proportion) == []
    assert faults("log", unit=True, **proportion | {"posterior_mean": 1.49}) == ["outside_unit:interval"]
    assert faults("log", unit=True, **proportion | {"posterior_mean_lower": -0.1}) == ["outside_unit:interval"]


def test_log_link_posterior_mean_overflow_is_exact() -> None:
    """On case12/poisson/n30, probe x1 at 10^0 .. 10^4 training ranges below
    the data with every other covariate at its median. Past the data the
    smooth extrapolates in its unpenalized linear null space, so eta grows
    linearly and Var(eta) quadratically, and the posterior mean
    exp(eta + Var(eta)/2) crosses DBL_MAX inside the probe: +inf is the
    correctly rounded value of every row past it, and every finite row of the
    same prediction matches the exact formula."""
    import gamfit

    from .worker import LOG_DBL_MAX, _overflows_exactly

    data = draw(12, "poisson", 30)
    model = gamfit.fit(data.train, data.spec.formula, family="poisson")
    x1 = data.train["x1"]
    reach = 10.0 ** np.arange(5)
    probe = {k: np.full(reach.size, np.median(v)) for k, v in data.train.items()}
    probe["x1"] = x1.min() - reach * (x1.max() - x1.min())
    pred = np.asarray(model.predict(probe), dtype=float).reshape(-1)
    bad = ~np.isfinite(pred)
    assert 0 < bad.sum() < reach.size
    assert _overflows_exactly(model, probe, pred)
    ok = {k: v[~bad] for k, v in probe.items()}
    design = model.design_matrix(ok)
    eta = design.offset + design.matrix @ design.posterior_center
    var = np.einsum(
        "ij,jk,ik->i",
        design.eta_gradient,
        design.covariance_conditional,
        design.eta_gradient,
    )
    assert np.all(eta + 0.5 * var < LOG_DBL_MAX)
    np.testing.assert_allclose(pred[~bad], np.exp(eta + 0.5 * var), rtol=1e-10)
