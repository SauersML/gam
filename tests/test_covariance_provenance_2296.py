"""Public Python acceptance for honest uncertainty covariance provenance (#2296).

The default interval policy chooses the best covariance definition the fitted
model can actually supply, and the result must identify that resolved source.
An explicit smoothing-corrected request must either produce that exact
definition or return a typed refusal, never silently downgrade to conditional
covariance.  A fit with no smoothing coordinates is an important exact case:
its smoothing correction is the unique zero-dimensional zero matrix, so the
corrected and conditional bands are numerically identical even though their
result-owned definition labels remain distinct.

These tests fit and predict through the installed ``gamfit`` surface.  No FFI
payload is mocked or edited.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import gamfit


def test_default_uncertainty_uses_and_reports_smoothing_corrected_covariance(tmp_path) -> None:
    """Default uncertainty resolves to corrected covariance, not conditional."""
    x = np.linspace(-1.0, 1.0, 96)
    y = (
        0.4
        + 0.8 * x
        + 1.1 * np.sin(2.6 * x)
        + 0.16 * np.cos(7.0 * x)
        + 0.05 * np.sin(19.0 * x)
    )
    model = gamfit.fit(
        {"x": x, "y": y},
        "y ~ s(x, k=10)",
        family="gaussian",
    )
    grid = {"x": np.linspace(-0.9, 0.9, 13)}

    default = model.predict(grid, interval=0.9, return_type="dict")
    smoothing = model.predict(
        grid,
        interval=0.9,
        covariance_mode="smoothing",
        return_type="dict",
    )
    conditional = model.predict(
        grid,
        interval=0.9,
        covariance_mode="conditional",
        return_type="dict",
    )

    assert default.covariance_source == "smoothing-corrected"
    assert default["covariance_source"] == "smoothing-corrected"
    assert smoothing.covariance_source == "smoothing-corrected"
    assert conditional.covariance_source == "conditional"

    default_se = np.asarray(default.posterior_mean_standard_error, dtype=float)
    smoothing_se = np.asarray(smoothing.posterior_mean_standard_error, dtype=float)
    conditional_se = np.asarray(conditional.posterior_mean_standard_error, dtype=float)
    np.testing.assert_array_equal(default_se, smoothing_se)
    assert np.any(default_se > conditional_se + 1e-10), (
        "the default interval is numerically indistinguishable from conditional "
        "covariance despite reporting smoothing-corrected provenance"
    )

    # The published corrected covariance is the first-order estimand
    # V_beta + J V_rho J^T (`UnifiedFitResult::beta_covariance_corrected`); the
    # added term is positive semidefinite, so every corrected SE is at least the
    # conditional one. Pin the method the fit publishes, so a change of method
    # reopens that question instead of passing silently (#2627).
    assert np.all(default_se >= conditional_se - 1e-10 * np.maximum(1.0, conditional_se))
    path = tmp_path / "model.gam"
    model.save(path)
    saved = json.loads(path.read_text())
    method = saved["model"]["fit_result"]["inference"]["smoothing_correction_method"]
    assert set(method) == {"FirstOrderIdentifiedSubspace"}, method


def test_default_uncertainty_publishes_conditional_when_no_correction_exists() -> None:
    """The DEFAULT resolves to the covariance the fit publishes and says so; an
    EXPLICIT corrected request cannot downgrade on a conditional-only fit."""
    x = np.linspace(0.0, 1.0, 48)
    # The exact constant-Gaussian solution is a complete, valid fit with a
    # zero conditional covariance.  There is no smoothing-parameter correction
    # to report, so it is the canonical reachable case: the fit publishes the
    # conditional definition (as its summary does) and every default surface
    # follows that same choice under its own label (#2779).
    model = gamfit.fit(
        {"x": x, "y": np.full_like(x, 2.75)},
        "y ~ s(x, k=8)",
        family="gaussian",
    )
    grid = {"x": np.array([0.2, 0.5, 0.8])}
    summary = model.summary()

    default = model.predict(grid, interval=0.9, return_type="dict")
    assert default.covariance_source == "conditional"
    assert summary.coefficient_se_source == default.covariance_source, (
        "the default band and summary() must price uncertainty off the same "
        f"definition: {summary.coefficient_se_source!r} vs {default.covariance_source!r}"
    )
    np.testing.assert_array_equal(np.asarray(default.posterior_mean_standard_error, dtype=float), np.zeros(3))

    # Naming the corrected definition is a requirement, not a policy: it
    # refuses rather than delivering the conditional band under a corrected
    # label. The producing seam is
    # `crates/gam-pyffi/src/manifold/geometry_ffi.rs`,
    # `.map_err(|err| format!("prediction failed: {err}"))`, which the predict
    # boundary raises as `DataError`.
    with pytest.raises(gamfit.errors.DataError) as raised:
        model.predict(grid, interval=0.9, covariance_mode="smoothing", return_type="dict")
    assert type(raised.value) is gamfit.errors.DataError
    assert str(raised.value) == (
        "prediction failed: Invalid input: fit result does not "
        "contain smoothing-corrected covariance"
    )

    partial = model.partial_dependence("s(x, k=8)", grid=grid["x"])
    assert partial.covariance_source == "conditional"
    np.testing.assert_array_equal(partial.se, np.zeros(3))

    conditional = model.predict(
        grid,
        interval=0.9,
        covariance_mode="conditional",
        return_type="dict",
    )
    assert conditional.covariance_source == "conditional"
    np.testing.assert_array_equal(
        np.asarray(conditional.posterior_mean_standard_error, dtype=float),
        np.zeros(3),
    )

def _weibull_survival_frame(seed: int = 2296, n: int = 400):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    scale = np.exp(0.5 + 1.0 * x)
    event_time = scale * rng.weibull(1.3, n)
    censor_time = rng.exponential(6.0, n)
    observed = np.minimum(event_time, censor_time)
    event = (event_time <= censor_time).astype(float)
    return {"time": observed, "event": event, "x": x}


def test_single_cause_survival_interval_labels_exact_fixed_outer_covariance() -> None:
    """#2296 close gate (survival): this parametric location-scale fit has no
    smoothing coordinates, so ``J Var(rho) J.T`` is exactly the zero matrix and
    smoothing-corrected covariance equals conditional covariance.  The default
    and explicit smoothing requests must therefore succeed with corrected
    provenance, while the explicit conditional request reports its own
    definition; all three bands must be bit-identical."""
    df = _weibull_survival_frame()
    model = gamfit.fit(
        df,
        "Surv(time, event) ~ x",
        survival_likelihood="location-scale",
    )
    new_data = {"time": np.array([2.0, 2.0]), "event": np.array([1.0, 1.0]),
                "x": np.array([0.2, 0.8])}

    default = model.predict(new_data, interval=0.9, return_type="dict")
    smoothing = model.predict(
        new_data,
        interval=0.9,
        covariance_mode="smoothing",
        return_type="dict",
    )

    conditional = model.predict(
        new_data,
        interval=0.9,
        covariance_mode="conditional",
        return_type="dict",
    )

    assert default.covariance_source == "smoothing-corrected"
    assert smoothing.covariance_source == "smoothing-corrected"
    assert conditional.covariance_source == "conditional"

    conditional_se = np.asarray(conditional.survival_se, dtype=float)
    assert conditional_se.shape[0] == 2
    assert np.all(np.isfinite(conditional_se))
    np.testing.assert_array_equal(
        np.asarray(default.survival_se, dtype=float),
        conditional_se,
    )
    np.testing.assert_array_equal(
        np.asarray(smoothing.survival_se, dtype=float),
        conditional_se,
    )

    # The band interpolates as the curve does: it holds the curve at every time,
    # on and off the grid, and closes on S(0) = 1.
    grid = np.asarray(default.times, dtype=float)
    times = np.concatenate([[0.0], grid, 0.5 * (grid[1:] + grid[:-1])])
    lower, upper = default.survival_interval_at(times)
    curve = default.survival_at(times)
    assert lower.shape == upper.shape == curve.shape
    assert np.all((0.0 <= lower) & (lower <= curve) & (curve <= upper) & (upper <= 1.0))
    np.testing.assert_array_equal(lower[:, 0], np.ones(2))
    assert np.any(upper - lower > 1e-3)

    # A point-only survival prediction consults no coefficient covariance and
    # must not claim one.
    plain = model.predict(new_data)
    assert plain.covariance_source is None
    assert plain.survival_interval_at(times) is None


def test_spline_scan_interval_refuses_corrected_and_labels_conditional() -> None:
    """#2296 close gate (specialized Python route): the exact O(n) spline-scan
    posterior variance is conditional on the profiled smoothing parameter. A
    corrected interval request (including the default) must refuse instead of
    silently returning the conditional band under an invented scan-specific
    label; the conditional request must be labeled ``"conditional"``."""
    rng = np.random.default_rng(22960)
    n = 200
    x = np.sort(rng.uniform(0.0, 1.0, n))
    y = np.sin(2.5 * np.pi * x) + 0.4 * x + rng.normal(0.0, 0.1, n)
    # The ps-basis single-smooth Gaussian form routes onto the exact O(n)
    # scan path (same recipe as the #2302 persistence acceptance).
    model = gamfit.fit(
        {"x": x, "y": y},
        'y ~ s(x, bs="ps", degree=3, penalty_order=2, double_penalty=False)',
    )
    grid = {"x": np.linspace(0.05, 0.95, 7)}

    # An EXPLICIT smoothing-corrected request refuses: no corrected object
    # exists for the profiled-lambda scan, and substituting the conditional
    # band under a corrected requirement would under-report uncertainty.
    with pytest.raises(gamfit.errors.GamfitError) as refusal:
        model.predict(
            grid, interval=0.9, covariance_mode="smoothing", return_type="dict"
        )
    assert "conditional" in str(refusal.value)

    # The DEFAULT (no mode named) is a policy, not a Vp requirement: it
    # resolves to the class's best-available definition and says so in the
    # result-owned label — conditional IS the scan's complete uncertainty.
    default = model.predict(grid, interval=0.9, return_type="dict")
    assert default["covariance_source"] == "conditional"

    conditional = model.predict(
        grid,
        interval=0.9,
        covariance_mode="conditional",
        return_type="dict",
    )
    assert conditional["covariance_source"] == "conditional"
    assert "spline-scan-posterior" not in str(conditional.get("covariance_source"))


def test_curved_link_interval_reports_point_and_band_sources_separately() -> None:
    """#2296 close gate (curved-link dual source): a binomial posterior-mean
    point integrates the CONDITIONAL posterior by definition, even when the
    band is smoothing-corrected — two facts one tag cannot represent. The
    payload must carry both, each owned by the evaluator result."""
    rng = np.random.default_rng(22961)
    n = 220
    x = rng.uniform(-1.0, 1.0, n)
    eta = 0.4 + 1.6 * np.sin(2.2 * x)
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
    model = gamfit.fit({"x": x, "y": y}, "y ~ s(x, k=8)", family="binomial")
    grid = {"x": np.linspace(-0.8, 0.8, 9)}

    smoothing = model.predict(grid, interval=0.9, return_type="dict")
    assert smoothing["covariance_source"] == "smoothing-corrected"
    assert smoothing["point_covariance_source"] == "conditional"

    conditional = model.predict(
        grid,
        interval=0.9,
        covariance_mode="conditional",
        return_type="dict",
    )
    assert conditional["covariance_source"] == "conditional"
    assert conditional["point_covariance_source"] == "conditional"


def test_summary_reports_definition_consistent_se_source() -> None:
    """#2296 close gate (summary provenance): the summary's SE column, the
    exported covariance, and their labels must come from ONE covariance
    definition, recorded on the payload."""
    x = np.linspace(-1.0, 1.0, 96)
    y = 0.3 + 0.9 * x + 1.2 * np.sin(2.4 * x) + 0.1 * np.cos(9.0 * x)
    model = gamfit.fit({"x": x, "y": y}, "y ~ s(x, k=10)", family="gaussian")
    summary = model.summary()
    se_source = summary.coefficient_se_source
    assert se_source == "smoothing-corrected"
    # This fixture has p = 10 coefficients, far below any size at which the
    # fit keeps its inference factorized (#3283), so it publishes the dense
    # matrix of the definition it reports. A missing matrix is a dropped
    # export, not a case to skip.
    kind = summary.covariance_kind
    covariance = summary.covariance
    assert kind is not None and covariance is not None, (
        "a dense p=10 Gaussian fit must export its covariance matrix and label: "
        f"covariance_kind={kind!r}, covariance is None={covariance is None}"
    )
    assert kind == se_source, (
        "summary paired a covariance matrix from one definition with SEs "
        f"from another: covariance_kind={kind!r}, se source={se_source!r}"
    )
    # The labels above are written from the same field, so their agreement
    # alone cannot detect a mixed pair. The numbers can: the SE column must be
    # sqrt(diag) of the exported matrix, coefficient by coefficient.
    covariance = np.asarray(covariance, dtype=float)
    p = len(summary.coefficients)
    assert covariance.shape == (p, p), (
        f"covariance shape {covariance.shape} does not match {p} coefficients"
    )
    std_errors = np.array(
        [float(row["std_error"]) for row in summary.coefficients], dtype=float
    )
    np.testing.assert_allclose(
        std_errors,
        np.sqrt(np.diag(covariance)),
        rtol=1e-12,
        atol=0.0,
        err_msg="summary std_error column is not sqrt(diag) of the exported covariance",
    )
    # Without the uncertainty of the smoothing parameter they would be these, to
    # rounding. It adds up to 0.6% here.
    conditional = np.asarray(
        model.design_matrix({"x": x}).covariance_conditional, dtype=float
    )
    assert np.any(std_errors > 1.001 * np.sqrt(np.diag(conditional)))
