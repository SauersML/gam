"""``summary().curvature_estimands`` and ``Model.curvature`` (#944). Whether the estimate is
right is checked in ``tests/identifiability/misc/constant_curvature_inference.rs``.
"""

import numpy as np
import pytest

import gamfit


def test_the_curvature_of_a_fit_is_reported() -> None:
    rng = np.random.default_rng(11)
    radius, angle = 0.45 * np.sqrt(rng.random(360)), 2.0 * np.pi * rng.random(360)
    data = {
        "x": radius * np.cos(angle),
        "z": radius * np.sin(angle),
        "y": 2.0 * np.exp(-2.0 * radius) + rng.normal(0.0, 0.05, 360),
    }
    model = gamfit.fit(data, "y ~ curv(x, z, centers=10)")
    (row,) = model.summary().curvature_estimands
    kappa = row["kappa_hat"]
    names = {1.0: "spherical", 0.0: "flat", -1.0: "hyperbolic"}
    assert (row["term_idx"], row["geometry"]) == (0, names[np.sign(kappa)])

    (report,) = model.curvature(data)
    assert report["kappa_hat"] == pytest.approx(kappa)
    assert report["ci_lo"] <= kappa <= report["ci_hi"]
    assert report["verdict"] in {"spherical", "hyperbolic", "flat", "indistinguishable"}
    assert report["flatness_lr_stat"] >= 0.0
    assert 0.0 <= report["flatness_p_value"] <= 1.0


def test_a_fit_without_a_curvature_reports_none() -> None:
    x = np.linspace(0.0, 1.0, 120)
    data = {"x": x, "y": np.sin(6.0 * x) + np.random.default_rng(3).normal(0.0, 0.1, 120)}
    model = gamfit.fit(data, "y ~ s(x)")
    assert model.summary().curvature_estimands == []
    assert model.curvature(data) == []
