"""The p-value of an irrelevant smooth beside a strong one.

In ``y ~ s(x) + s(z)`` with ``z`` independent of ``y``, REML shrinks ``s(z)`` to
its penalty boundary. An earlier test built from the shrunken coefficients
reported ``p = 0`` for it on nearly every draw. The p-value must reject at its
level, and still find ``s(x)``.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

pytest: Any = importlib.import_module("pytest")

pytest.importorskip("gamfit._rust")

import gamfit


N_SEEDS = 25
N = 600
ALPHA = 0.05


def _smooth_pvalues(seed: int) -> dict[str, dict[str, float]]:
    """Fit ``y ~ s(x) + s(z)`` where y depends only on x and z is pure noise,
    independent of y. Return {term_name: {'p_value':..., 'edf':...}}."""
    rng = np.random.default_rng(20_000 + seed)
    x = rng.uniform(0.0, 1.0, N)
    z = rng.uniform(0.0, 1.0, N)  # drawn independently of y -> genuinely null
    y = np.sin(3.0 * x) + 0.3 * rng.standard_normal(N)
    data = {"x": x, "z": z, "y": y}
    model = gamfit.fit(data, "y ~ s(x) + s(z)")
    out: dict[str, dict[str, float]] = {}
    for term in model.summary().smooth_terms:
        out[term["name"]] = {
            "p_value": float(term["p_value"]),
            "edf": float(term["edf"]),
        }
    return out


def test_irrelevant_smooth_term_pvalue_is_calibrated_with_a_strong_coterm() -> None:
    reject_z = 0
    reject_x = 0
    edfs_z: list[float] = []
    pvals_z: list[float] = []
    for seed in range(N_SEEDS):
        terms = _smooth_pvalues(seed)
        assert "s(z)" in terms and "s(x)" in terms, terms.keys()
        pz = terms["s(z)"]["p_value"]
        px = terms["s(x)"]["p_value"]
        edfs_z.append(terms["s(z)"]["edf"])
        pvals_z.append(pz)
        reject_z += int(pz < ALPHA)
        reject_x += int(px < ALPHA)

    rate_z = reject_z / N_SEEDS
    rate_x = reject_x / N_SEEDS

    # The engine genuinely shrinks the noise term: its EDF is small (~<2), i.e.
    # the *fit* correctly judges s(z) to be near-null. The pre-condition guards
    # that we are in that regime (a correct fit with an over-confident test),
    # not testing an over-fit term.
    assert np.median(edfs_z) < 3.0, (
        "precondition: the irrelevant smooth should be shrunk toward null; "
        f"median EDF was {np.median(edfs_z):.3f}"
    )

    # Power control: the genuinely-relevant s(x) must be detected on (nearly)
    # every draw. This keeps the calibration check below well-posed — a fix that
    # merely inflated every p-value would fail here.
    assert rate_x >= 0.8, (
        f"s(x) carries a strong signal but was detected on only {rate_x:.2%} "
        "of draws; the term test has lost power"
    )

    # Calibration: a smooth of a covariate drawn independently of the response
    # is null, so its p-value is ~Uniform(0,1) and the rejection rate at the 5%
    # level is 0.05. More than 7 of 25 then has probability 2e-5.
    assert reject_z <= 7, (
        f"s(z) is pure noise (independent of y) yet was flagged significant at "
        f"alpha={ALPHA} on {rate_z:.0%} of {N_SEEDS} independent draws "
        f"(median p-value {np.median(pvals_z):.3g}, median EDF "
        f"{np.median(edfs_z):.3f}). A calibrated per-term test rejects ~5%; "
        "the test is inflated when a strong co-term is present."
    )
