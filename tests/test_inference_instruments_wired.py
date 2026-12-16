"""The Lawley likelihood-ratio Bartlett correction (#939) through ``gamfit.inference``."""

from __future__ import annotations

import math

import numpy as np
import pytest

gamfit = pytest.importorskip("gamfit")
pytest.importorskip("gamfit._rust")


def test_lawley_bartlett_factor_exponential_fixture():
    # Exponential (Gamma-log, phi=1), intercept-only: ε_0 = 0 so the factor is
    # the certified textbook c = 1 + 1/(6n).
    n = 32
    design = np.ones((n, 1))
    eta = np.full(n, 0.4)
    out = gamfit.inference.lawley_bartlett_factor(
        design, "gamma", eta, 0, 1, 1.0, dispersion=1.0, lr_statistic=5.0
    )
    assert out["bartlett_factor"] == pytest.approx(1.0 + 1.0 / (6.0 * n), rel=1e-8)
    # Corrected statistic divides by the factor; corrected p-value is larger.
    assert out["corrected_statistic"] == pytest.approx(5.0 / out["bartlett_factor"])
    assert out["p_value_corrected"] >= out["p_value_uncorrected"]


def test_lawley_bartlett_factor_estimated_lambda_reaches_python():
    n = 50
    z = np.linspace(-0.5, 0.5, n)
    design = np.column_stack([np.ones(n), z])
    eta = 0.3 + 0.6 * z
    penalty = np.diag([0.0, 3.0])
    rho_cov = np.array([[0.8]])

    conditional = gamfit.inference.lawley_bartlett_factor(
        design,
        "poisson",
        eta,
        1,
        2,
        1.0,
        penalty=penalty,
        lr_statistic=4.0,
    )
    estimated = gamfit.inference.lawley_bartlett_factor_estimated_lambda(
        design,
        "poisson",
        eta,
        1,
        2,
        1.0,
        penalty=penalty,
        components=[penalty],
        rho_cov=rho_cov,
        lr_statistic=4.0,
    )

    assert estimated["bartlett_factor_conditional"] == pytest.approx(
        conditional["bartlett_factor"]
    )
    assert estimated["rho_variation_shift"] != pytest.approx(0.0, abs=1e-10)
    assert estimated["mean_shift"] == pytest.approx(
        estimated["mean_shift_conditional"] + estimated["rho_variation_shift"]
    )
    # The fixed-λ shift is the reference's scale; the ρ̂-variation increment is
    # an additive location, never divided by ref_df.
    assert estimated["bartlett_factor"] == pytest.approx(
        estimated["bartlett_factor_conditional"]
    )
    assert estimated["bartlett_factor"] == pytest.approx(
        1.0 + estimated["mean_shift_conditional"]
    )
    assert estimated["corrected_statistic"] == pytest.approx(
        max(4.0 - estimated["rho_variation_shift"], 0.0)
        / estimated["bartlett_factor"]
    )
    assert estimated["p_value_corrected"] >= 0.0

    # ½·tr(H·Cov) with H symmetric reads only the symmetric part of Cov, so an
    # input whose triangles differ is its symmetrization, not a refusal.
    def rho_shift(cov):
        return gamfit.inference.lawley_bartlett_factor_estimated_lambda(
            design,
            "poisson",
            eta,
            1,
            2,
            1.0,
            penalty=penalty,
            components=[0.5 * penalty, 0.5 * penalty],
            rho_cov=cov,
        )["rho_variation_shift"]

    assert rho_shift(np.array([[1.0, 0.25], [0.20, 1.0]])) == pytest.approx(
        rho_shift(np.array([[1.0, 0.225], [0.225, 1.0]])), rel=1e-12
    )
    with pytest.raises(ValueError, match="must be non-negative"):
        rho_shift(np.array([[-1.0, 0.0], [0.0, 1.0]]))


def test_smooth_significance_auto_applies_lawley_and_surfaces_material_flag():
    # #939/#1063 deliverable (4): the magic per-term LR Bartlett correction is
    # auto-applied on the smooth-term significance test and its >10% materiality
    # diagnostic is surfaced alongside the first-order p-value.
    rng = np.random.default_rng(11)
    n = 80
    x = np.sort(rng.uniform(0.0, 1.0, size=n))
    # A genuine non-flat smooth (so the term is significant) with Poisson noise.
    mu = np.exp(0.5 + 1.2 * np.sin(2.0 * math.pi * x))
    y = rng.poisson(mu).astype(float)
    frame = {"y": y, "x": x}
    model = gamfit.fit(frame, "y ~ s(x)", family="poisson")

    rows = model.smooth_significance(frame)
    assert rows, "expected at least one penalized smooth term"
    row = rows[0]
    # Every documented field is present.
    for key in (
        "name",
        "statistic_lr",
        "ref_df",
        "bartlett_factor",
        "statistic_corrected",
        "p_value_uncorrected",
        "p_value_corrected",
        "material",
        "correction_provenance",
    ):
        assert key in row, f"smooth_significance row missing '{key}'"
    # Poisson carries closed-form Lawley jets, so the correction auto-applies.
    assert row["correction_provenance"] == "lawley_lr_fixed_lambda"
    # The corrected statistic is the raw LR divided by the fixed-λ factor; the
    # λ̂-sampling variation is in the reference's selection replay, not in W*.
    assert row["statistic_corrected"] == pytest.approx(
        row["statistic_lr"] / row["bartlett_factor"], rel=1e-9
    )
    # `material` is a bool and is consistent with the 10% rule it documents.
    assert isinstance(row["material"], bool)
    factor_move = abs(row["bartlett_factor"] - 1.0)
    p_lo = min(row["p_value_uncorrected"], row["p_value_corrected"])
    p_hi = max(row["p_value_uncorrected"], row["p_value_corrected"])
    p_move = (p_hi - p_lo) / max(p_hi, np.finfo(float).tiny)
    assert row["material"] == bool(factor_move > 0.10 or p_move > 0.10)


def test_glm_full_conformal_reaches_python_with_the_route_engine() -> None:
    # #942: the public instrument is the certified engine of the predict route.
    rng = np.random.default_rng(7)
    n = 24
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    eta = x @ np.array([0.3, 1.1])
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
    out = gamfit.inference.glm_full_conformal(
        x, y, np.eye(2), np.array([1.0, 0.6]), "bernoulli", 0.2
    )
    assert out["alpha"] == 0.2
    assert out["set_kind"] == "conservative_enclosure"
    pieces = [tuple(piece) for piece in out["intervals"]]
    for lo, hi in pieces:
        # Bernoulli pieces are integer runs inside the support {0, 1}.
        assert 0.0 <= lo <= hi <= 1.0
        assert lo in (0.0, 1.0) and hi in (0.0, 1.0)
    assert pieces == sorted(pieces)

    counts = rng.poisson(3.0, size=n).astype(float)
    with pytest.raises(ValueError, match="theta"):
        gamfit.inference.glm_full_conformal(
            x, counts, np.eye(2), np.array([1.0, 0.0]), "negative_binomial", 0.2
        )
    with pytest.raises(ValueError, match="theta"):
        gamfit.inference.glm_full_conformal(
            x, counts, np.eye(2), np.array([1.0, 0.0]), "poisson", 0.2, theta=2.0
        )
