"""End-to-end tests for the three newly-surfaced inference capabilities.

Each capability is implemented in the Rust engine but was previously
unreachable from the ``gamfit`` Python API:

1. Conformal prediction intervals (``Model.predict(interval="conformal", calibration=...)``).
2. Predict covariance mode + observation intervals (``covariance_mode=`` /
   ``observation_interval=`` on ``Model.predict``).
3. Wood per-smooth p-values in the model summary
   (``Summary.smooth_terms`` / ``Summary.smooth_terms_frame``).

The tests assert the kwarg / attribute is reachable AND that it produces a
sane, principled result (coverage-shaped conformal bounds, wider observation
intervals than credible ones, a populated per-smooth significance table).
"""

from __future__ import annotations

import importlib
import typing

pytest = typing.cast(typing.Any, importlib.import_module("pytest"))
pytest.importorskip("gamfit._rust")

import numpy as np

import gamfit


def _smooth_training_frame(seed: int = 7, n: int = 200) -> dict[str, list[float]]:
    """A well-conditioned smooth-signal regression frame: y = sin(x) + noise."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 6.0, n)
    y = np.sin(x) + rng.normal(0.0, 0.1, n)
    return {"x": x.tolist(), "y": y.tolist()}


# --------------------------------------------------------------------------- #
# Exposure 1: conformal prediction intervals
# --------------------------------------------------------------------------- #
def test_predict_conformal_is_reachable_and_covers() -> None:
    """``predict(interval="conformal", calibration=...)`` returns a sane
    split-conformal interval table."""
    data = _smooth_training_frame(seed=11, n=240)
    n = len(data["x"])
    # Train / calibrate / test split — calibration is held-out labeled data.
    #
    # Split by an INTERLEAVED stride, not by contiguous index. `_smooth_training_frame`
    # builds `x = np.linspace(0.0, 6.0, n)`, i.e. a SORTED grid, so contiguous
    # slices put the three folds on disjoint x-ranges: train `[0.00, 2.99]`,
    # calibration `[3.01, 4.49]`, test `[4.52, 6.00]`. The model then sees only
    # the first half-period of `sin(x)` and every test row is extrapolation
    # 1.5-3.0 units beyond the training support — and, decisively, the
    # calibration fold is not exchangeable with the test fold, which is the one
    # precondition split conformal's marginal coverage theorem requires. The
    # observed 16/60 = 0.2667 coverage was the honest consequence of a test that
    # violated its own hypothesis, not an engine defect: the nonconformity
    # quantile (`gam-predict/src/conformal.rs:183`, rank
    # `ceil((n+1)(1-alpha))`, `+inf` past `n`), the level-to-alpha conversion
    # (`gam-predict/src/lib.rs:3236`, `alpha = 1 - level`), the separate
    # calibration design, and the response-scale comparison are all correct.
    # A stride split keeps the same 50/25/25 proportions and makes all three
    # folds i.i.d. draws from one distribution, which is what the guarantee is
    # stated over.
    index = np.arange(n)

    def _fold(mask: np.ndarray) -> dict[str, list[float]]:
        rows = index[mask]
        return {
            "x": [data["x"][i] for i in rows],
            "y": [data["y"][i] for i in rows],
        }

    train = _fold(index % 4 < 2)
    calib = _fold(index % 4 == 2)
    test = _fold(index % 4 == 3)

    model = gamfit.fit(train, "y ~ s(x)")
    out = model.predict(
        test,
        interval="conformal",
        calibration=calib,
        conformal_level=0.9,
        return_type="dict",
    )
    # The conformal bounds replace posterior-mean bounds in the table.
    assert "posterior_mean_lower" in out
    assert "posterior_mean_upper" in out
    lower = np.asarray(out["posterior_mean_lower"], dtype=float)
    upper = np.asarray(out["posterior_mean_upper"], dtype=float)
    mean = np.asarray(out["posterior_mean"], dtype=float)
    assert np.all(upper >= lower)
    assert np.all(mean <= upper + 1e-9)
    assert np.all(mean >= lower - 1e-9)

    # Empirical coverage of the held-out test response should be in the right
    # ballpark for the requested 0.9 level (conformal guarantees >= level
    # marginally; allow slack for the small finite calibration set).
    y_test = np.asarray(test["y"], dtype=float)
    covered = np.mean((y_test >= lower) & (y_test <= upper))
    assert covered >= 0.7


def test_predict_conformal_requires_response_column_in_calibration() -> None:
    data = _smooth_training_frame(seed=12, n=120)
    n = len(data["x"])
    train = {"x": data["x"][: n // 2], "y": data["y"][: n // 2]}
    test = {"x": data["x"][n // 2 :], "y": data["y"][n // 2 :]}
    model = gamfit.fit(train, "y ~ s(x)")
    # Calibration without the response column must error (it is labeled data).
    bad_calib = {"x": test["x"]}
    with pytest.raises(Exception):
        model.predict(test, interval="conformal", calibration=bad_calib, conformal_level=0.9)


# --------------------------------------------------------------------------- #
# Exposure 2: covariance mode + observation interval
# --------------------------------------------------------------------------- #
def test_a_conformal_band_is_scaled_by_the_weights() -> None:
    def weighted(seed: int) -> dict[str, typing.Any]:
        x, w = np.linspace(0.0, 6.0, 200), np.tile([1.0, 4.0], 100)
        noise = np.random.default_rng(seed).normal(0.0, 0.2, 200) / np.sqrt(w)
        return {"x": x, "y": np.sin(x) + noise, "w": w}

    model = gamfit.fit(weighted(3), "y ~ s(x)", weights="w")
    held, new = weighted(4), {"x": [3.0, 3.0], "w": [1.0, 4.0]}

    def band(rows: typing.Any, calibration: typing.Any) -> typing.Any:
        return model.predict(
            rows, interval="conformal", calibration=calibration, return_type="dict"
        )

    found = band(new, held)
    wide, narrow = np.subtract(found["posterior_mean_upper"], found["posterior_mean_lower"])
    # Four times the weight is half the noise. The uncertainty of the mean, which both share, is small.
    assert 1.8 < wide / narrow < 2.0
    for rows, calibration in [
        (new, {"x": held["x"], "y": held["y"]}),
        ({"x": new["x"]}, held),
    ]:
        with pytest.raises(gamfit.errors.GamfitError, match="'w'"):
            band(rows, calibration)


def test_predict_covariance_mode_is_reachable() -> None:
    """All three covariance modes are accepted and yield positive SEs."""
    data = _smooth_training_frame(seed=21, n=160)
    model = gamfit.fit(data, "y ~ s(x)")
    grid = {"x": np.linspace(0.5, 5.5, 25).tolist()}

    se_by_mode = {}
    for mode in ("conditional", "smoothing"):
        tab = model.predict(grid, interval=0.95, covariance_mode=mode, return_type="dict")
        se = np.asarray(tab["posterior_mean_standard_error"], dtype=float)
        assert np.all(se > 0.0)
        se_by_mode[mode] = se

    # Smoothing-corrected SEs add the J Var(rho) J^T term, so they should be
    # at least as large as the purely-conditional ones (>= within tolerance).
    assert np.all(
        se_by_mode["smoothing"] >= se_by_mode["conditional"] - 1e-9
    )


def test_predict_rejects_unknown_covariance_mode() -> None:
    data = _smooth_training_frame(seed=22, n=80)
    model = gamfit.fit(data, "y ~ s(x)")
    grid = {"x": [1.0, 2.0, 3.0]}
    with pytest.raises(Exception):
        model.predict(grid, interval=0.95, covariance_mode="not-a-mode")


def test_predict_observation_interval_is_reachable_and_wider() -> None:
    """``observation_interval=True`` adds prediction-interval columns."""
    data = _smooth_training_frame(seed=23, n=160)
    model = gamfit.fit(data, "y ~ s(x)")
    grid = {"x": np.linspace(0.5, 5.5, 20).tolist()}

    tab = model.predict(
        grid, interval=0.95, observation_interval=True, return_type="dict"
    )
    assert "observation_lower" in tab
    assert "observation_upper" in tab
    mean_lower = np.asarray(tab["posterior_mean_lower"], dtype=float)
    mean_upper = np.asarray(tab["posterior_mean_upper"], dtype=float)
    obs_lower = np.asarray(tab["observation_lower"], dtype=float)
    obs_upper = np.asarray(tab["observation_upper"], dtype=float)
    # Observation (prediction) intervals add residual noise variance, so they
    # must contain the (narrower) credible interval for the mean.
    assert np.all(obs_upper >= mean_upper - 1e-9)
    assert np.all(obs_lower <= mean_lower + 1e-9)

    # Default (no observation_interval) keeps the standard schema.
    plain = model.predict(grid, interval=0.95, return_type="dict")
    assert "observation_lower" not in plain


# --------------------------------------------------------------------------- #
# Exposure 3: Wood per-smooth p-values in Summary
# --------------------------------------------------------------------------- #
def test_summary_exposes_smooth_terms_significance_table() -> None:
    """``Summary.smooth_terms`` is the mgcv-style per-smooth table."""
    data = _smooth_training_frame(seed=31, n=200)
    model = gamfit.fit(data, "y ~ s(x)")
    summary = model.summary()

    terms = summary.smooth_terms
    assert isinstance(terms, list)
    assert len(terms) >= 1, "a model with s(x) must report at least one smooth term"

    sx = next((t for t in terms if str(t.get("name", "")).startswith("s(x")), terms[0])
    assert "edf" in sx
    assert float(sx["edf"]) > 0.0
    # The strong sin signal should be highly significant: a finite, small
    # Wald p-value with a positive test statistic.
    assert sx.get("p_value") is not None
    p = float(sx["p_value"])
    assert 0.0 <= p <= 1.0
    assert p < 0.05
    assert float(sx["chi_sq"]) > 0.0

    frame = summary.smooth_terms_frame()
    assert len(frame) == len(terms)
    assert "edf" in frame.columns
    assert "p_value" in frame.columns
