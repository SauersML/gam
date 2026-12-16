import pytest

np = pytest.importorskip("numpy")

from gamfit import fit
from gamfit._binding import rust_module
from gamfit._sampling import PosteriorSamples


def test_sampling_and_diagnostics_regressions():
    ffi = rust_module()

    # This arm compares two routes into the posterior sampler, so its fitted
    # Gaussian must have a non-degenerate posterior.  An exactly affine
    # response gives the unpenalized ``y ~ x`` fit zero residual variance and
    # therefore no probability distribution to sample.  Keep the fixture
    # deterministic while adding genuine residual variation that the linear
    # model cannot absorb.
    rows = [
        {"x": float(v), "y": float(1.0 + 2.0 * v + 0.15 * v * v)}
        for v in np.linspace(-1.0, 1.0, 16)
    ]
    model = fit(rows, "y ~ x")
    cfg = dict(samples=20, seed=123)
    py_draws = model.sample(rows, **cfg)
    from gamfit._tables import normalize_table

    table_rows, _ = normalize_table(rows)
    payload = ffi.sample_table(model._prediction_model, table_rows, cfg["samples"], cfg["seed"])
    direct_draws = PosteriorSamples.from_ffi_payload(payload, model=model._prediction_model)
    assert np.array_equal(py_draws.samples, direct_draws.samples), "Python Model.sample and direct Rust sample_table should return identical NUTS draws for the same seed."

    diag = model.diagnose(rows)
    observed = [row["y"] for row in rows]
    predicted = np.asarray(model.predict(rows), dtype=float)
    residuals = np.asarray(diag.residuals, dtype=float)
    expected_residuals = np.asarray(observed, dtype=float) - predicted
    assert np.allclose(residuals, expected_residuals), "Residuals should equal observed minus predicted mean."
    assert diag.metrics["n_obs"] == len(rows), "n_obs should equal the number of observations."
    assert diag.metrics["mae"] == pytest.approx(np.mean(np.abs(expected_residuals))), "MAE should equal mean absolute residual."
    assert diag.metrics["rmse"] == pytest.approx(np.sqrt(np.mean(expected_residuals**2))), "RMSE should equal square root of mean squared residual."
    assert diag.metrics["bias"] == pytest.approx(np.mean(expected_residuals)), "Bias should equal mean residual."
    y = np.asarray(observed, dtype=float)
    sst = np.sum((y - y.mean()) ** 2)
    sse = np.sum((y - predicted) ** 2)
    assert diag.metrics["r_squared"] == pytest.approx(1.0 - sse / sst), "R-squared should match one minus SSE over SST."
