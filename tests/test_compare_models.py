"""``compare_models`` ranks fits by the corrected AIC, which counts the scale and that the smoothing
parameters are estimates. It prints the numbers of each model's own summary.
"""

import json
import math
import re
import subprocess

import numpy as np
import pytest

import gamfit

NAMES = ["truth", "noise"]


def _data(rng, n=200):
    x, z = rng.uniform(0.0, 1.0, (2, n))
    return {"x": x, "z": z, "y": np.sin(2.0 * np.pi * x) + rng.normal(0.0, 0.5, n)}


@pytest.fixture(scope="module")
def pair():
    """A smooth, and the same with one of noise beside it."""
    data = _data(np.random.default_rng(7))
    return [gamfit.fit(data, formula) for formula in ("y ~ s(x)", "y ~ s(x) + s(z)")]


def test_a_smooth_of_noise_loses():
    """Without the correction it won 9 of these 20. With it, it wins 2."""
    rng = np.random.default_rng(7)
    wins = 0
    for _ in range(20):
        data = _data(rng)
        fits = [gamfit.fit(data, formula) for formula in ("y ~ s(x)", "y ~ s(x) + s(z)")]
        found = gamfit.compare_models(fits, names=NAMES)
        assert found["criterion"] == "aic_corrected"
        wins += found["winner"] == "truth"
    assert wins >= 15, wins


def _assert_aic(summary, scale_dof):
    assert summary.aic_corrected_unavailable is None and summary.scale_dof == scale_dof
    assert summary.edf_corrected >= summary.edf_total
    for found, edf in (
        (summary.aic_conditional, summary.edf_total),
        (summary.aic_corrected, summary.edf_corrected),
    ):
        expected = -2.0 * summary.log_likelihood + 2.0 * (edf + scale_dof)
        assert found == pytest.approx(expected)


def test_the_ranking_has_the_numbers_of_the_summaries(pair):
    found = gamfit.compare_models(pair, names=NAMES)
    summaries = dict(zip(NAMES, (model.summary() for model in pair)))
    best = min(summary.aic_corrected for summary in summaries.values())
    assert summaries[found["winner"]].aic_corrected == best
    assert {row["name"] for row in found["ranking"]} == set(NAMES)
    for row in found["ranking"]:
        summary = summaries[row["name"]]
        _assert_aic(summary, 1.0)
        assert row["aic_corrected"] == summary.aic_corrected
        assert row["aic_conditional"] == summary.aic_conditional
        assert row["edf_corrected"] == summary.edf_corrected
        assert row["edf_conditional"] == summary.edf_total
        assert row["delta_aic"] == pytest.approx(summary.aic_corrected - best)
        assert row["evidence_ratio"] == pytest.approx(math.exp(0.5 * row["delta_aic"]))


def test_the_marginal_likelihood_is_that_of_the_summary():
    """It has a constant for the directions without a penalty, here the intercept. The table once
    added it and the summary did not."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-3.0, 3.0, 300)
    data = {"x": x, "x2": x**2, "x3": x**3, "y": np.sin(1.5 * x) + rng.normal(0.0, 0.5, 300)}
    fits = [gamfit.fit(data, formula) for formula in ("y ~ s(x)", "y ~ x + x2 + x3")]
    summaries = dict(zip(["smooth", "cubic"], (model.summary() for model in fits)))
    table = gamfit.compare_models(fits, names=list(summaries))["score_table"]
    assert {row["name"] for row in table} == set(summaries)
    for row in table:
        summary = summaries[row["name"]]
        assert row["reml_score"] == pytest.approx(summary.reml_score, rel=1e-9)
        assert summary.null_dim == 1
        constant = 0.5 * math.log(2.0 * math.pi * summary.scale)
        assert summary.reml_score - summary.raw_reml_score == pytest.approx(constant, rel=1e-9)
        assert abs(constant) > 1e-3


@pytest.mark.parametrize(
    ("family", "draw", "scale_dof"),
    [
        ("binomial", lambda eta, rng: rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))), 0.0),
        ("poisson", lambda eta, rng: rng.poisson(np.exp(eta)), 0.0),
        ("gamma", lambda eta, rng: rng.gamma(4.0, np.exp(eta) / 4.0), 1.0),
    ],
)
def test_other_families_have_a_corrected_aic(family, draw, scale_dof):
    rng = np.random.default_rng(11)
    x, z = rng.uniform(0.0, 1.0, (2, 400))
    data = {"x": x, "z": z, "y": draw(np.sin(2.0 * np.pi * x), rng).astype(float)}
    _assert_aic(gamfit.fit(data, "y ~ s(x) + s(z)", family=family).summary(), scale_dof)


def test_ten_smoothing_parameters_have_a_corrected_aic():
    rng = np.random.default_rng(5)
    data = {f"x{j}": rng.uniform(0.0, 1.0, 400) for j in range(1, 6)}
    data["y"] = np.sin(2.0 * np.pi * data["x1"]) + data["x2"] ** 2 + rng.normal(0.0, 0.5, 400)
    summary = gamfit.fit(data, "y ~ s(x1) + s(x2) + s(x3) + s(x4) + s(x5)").summary()
    assert len(summary.lambdas) == 10 and summary.edf_corrected > summary.edf_total
    _assert_aic(summary, 1.0)


def test_survival_models_with_different_baselines_compare():
    """Both have the likelihood of the same event times, whatever their names."""
    rng = np.random.default_rng(42)
    age = rng.uniform(40.0, 75.0, 400)
    scale = 20.0 * np.exp(-0.03 * (age - 55.0))
    death, end = scale * rng.weibull(1.5, 400), rng.uniform(5.0, 40.0, 400)
    event, time = (death <= end).astype(float), np.minimum(death, end)
    data = {"entry": np.zeros(400), "exit": time, "event": event, "age": age}
    fits = [
        gamfit.fit(data, "Surv(entry, exit, event) ~ s(age)", **options)
        for options in ({"survival_likelihood": "weibull"}, {})
    ]
    assert fits[0].family_name != fits[1].family_name
    assert len(gamfit.compare_models(fits, names=["weibull", "flexible"])["ranking"]) == 2
    # The curve the times were drawn from. The likelihood of a fit exceeds its by about half the
    # effective degrees of freedom; one of log times would be off by the sum of log(time).
    hazard = 1.5 / time * (time / scale) ** 1.5
    truth = np.sum(event * np.log(hazard) - (time / scale) ** 1.5)
    for model in fits:
        summary = model.summary()
        assert abs(summary.log_likelihood - truth) < 10.0
        _assert_aic(summary, summary.scale_dof)
        assert summary.scale_dof == 0.0


def test_a_fit_without_a_corrected_aic_is_refused_with_the_reason(pair):
    data = _data(np.random.default_rng(3), 300)
    model = gamfit.fit(data, "y ~ s(x)", noise_formula="s(x)")
    reason = model.summary().aic_corrected_unavailable
    assert reason is not None and model.summary().aic_corrected is None
    with pytest.raises(ValueError, match=re.escape(reason)):
        gamfit.compare_models([pair[0], model], names=["one", "two"])
    with pytest.raises(TypeError, match="gamfit.Model"):
        gamfit.compare_models([{"aic_corrected": 1.0}], names=["a table"])


def test_the_program_prints_the_same_comparison(pair, tmp_path, gam_program):
    paths = [tmp_path / f"{name}.gam" for name in NAMES]
    for model, path in zip(pair, paths):
        model.save(path)
    command = [gam_program, "compare", *map(str, paths), "--names", *NAMES]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == gamfit.compare_models(pair, names=NAMES)
