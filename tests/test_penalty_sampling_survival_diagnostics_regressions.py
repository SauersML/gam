import json

import pytest

np = pytest.importorskip("numpy")

from gamfit import fit
from gamfit._binding import rust_module
from gamfit._diagnostics import Diagnostics
from gamfit.penalties import (
    ARDPenalty,
    AuxConditionalPriorPenalty,
    BlockOrthogonalityPenalty,
    BlockSparsityPenalty,
    HarmonicRoughnessPenalty,
    IvaeRidgeMeanGauge,
    MechanismSparsityPenalty,
    MonotonicityPenalty,
    NestedPrefixPenalty,
    NuclearNormPenalty,
    OrderedBetaBernoulliPenalty,
    OrthogonalityPenalty,
    ParametricAuxConditionalPriorPenalty,
    ScadMcpPenalty,
    SheafConsistencyPenalty,
    SmoothThresholdPenalty,
    SoftmaxAssignmentSparsityPenalty,
    SparsityPenalty,
    TopKActivationPenalty,
    TotalVariationPenalty,
)
from gamfit.smooth import LatentCoord
from gamfit._sampling import PosteriorSamples


def test_the_engine_reads_every_field_of_a_penalty():
    t = np.linspace(-1.0, 1.0, 8).reshape(4, 2)
    groups = [[0], [1]]
    edges = [(0, 2), (np.int64(1), 3)]
    rows = np.eye(2) + np.zeros((4, 2, 2))
    aux = np.linspace(0.0, 1.0, 4)[:, None]
    schedule = {"tau_start": 1.0, "tau_min": 0.1, "decay": "geometric", "steps": np.int64(5)}
    penalties = [
        ARDPenalty(1.5),
        AuxConditionalPriorPenalty(rows, 1.5, True),
        BlockOrthogonalityPenalty(groups, 1.5, True),
        BlockSparsityPenalty(groups, 1.5, 1e-3, True),
        HarmonicRoughnessPenalty([0.0, 1.0], 1.5, True),
        IvaeRidgeMeanGauge(aux, 1.5, 1e-3, True),
        MonotonicityPenalty(1.5, -1, 1e-2, True),
        NestedPrefixPenalty([1, 2], [1.0, 0.5], 1e-3, True),
        NuclearNormPenalty(1.5, 1e-3, 1, True),
        OrderedBetaBernoulliPenalty(1.5, 0.8, True, temperature_schedule=schedule),
        OrthogonalityPenalty(1.5, True),
        ParametricAuxConditionalPriorPenalty(aux, [1.0, 2.0], [0.5, 0.5], [[0.0], [0.1]], 1.5, True),
        ScadMcpPenalty(1.5, 3.0, "scad", 1e-3, True),
        SheafConsistencyPenalty([(0, 1)], [np.eye(2)], 1.5),
        SmoothThresholdPenalty([0.1, 0.2], 1.5, 1e-2),
        SoftmaxAssignmentSparsityPenalty(0.9),
        SparsityPenalty("smooth_l1", 1.5, 1e-2, True, True),
        TopKActivationPenalty(1, 1.5),
        TotalVariationPenalty(1.5, edges, 1e-3, True),
    ]
    values = [penalty.value_grad(t)[0] for penalty in penalties]
    assert np.all(np.isfinite(values))
    assert sum(penalties).value(t) == pytest.approx(sum(values))
    assert MechanismSparsityPenalty(groups, 1.5, 1e-3, True).value(t) > 0.0


def test_a_bad_penalty_is_refused_by_the_engine_with_the_field():
    t = np.zeros((4, 2))
    for penalty, reason in [
        (ARDPenalty(0.0), r"penalties\[0\]\.weight must be > 0; got 0"),
        (OrthogonalityPenalty("auto"), r"penalties\[0\]\.weight cannot be read"),
        (ARDPenalty() + TopKActivationPenalty(3), r"penalties\[1\]: .*k <= latent_dim"),
        (SparsityPenalty("hoyer", smoothing_eps=0.1), r"penalties\[0\]\.smoothing_eps is not a field"),
    ]:
        with pytest.raises(ValueError, match=reason):
            penalty.value_grad(t)
    with pytest.raises(ValueError, match="latents declares"):
        fit(
            {"y": np.zeros(4)}, "y ~ s(t, bs='duchon')",
            latents={"t": LatentCoord(n=4, d=1)}, penalties=[ARDPenalty(target="z")],
        )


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
    # #1512: ffi.sample_table now takes the normalized STRING-cell table that
    # Model.sample() builds via normalize_table (rows: list[list[str]]), not raw
    # float cells — passing floats raises "TypeError: 'float' object is not an
    # instance of 'str' while processing 'rows'". Build the table exactly as the
    # Model.sample() path does so the direct-FFI comparison is apples-to-apples.
    from gamfit._tables import normalize_table

    headers, table_rows, _ = normalize_table(rows)
    payload = ffi.sample_table(model._prediction_model, headers, table_rows, cfg["samples"], cfg["seed"])
    direct_draws = PosteriorSamples.from_ffi_payload(payload, model=model._prediction_model)
    assert np.array_equal(py_draws.samples, direct_draws.samples), "Python Model.sample and direct Rust sample_table should return identical NUTS draws for the same seed."

    observed = [0.0, 1.0, 2.0]
    predicted = {
        "posterior_mean": [0.0, 1.5, 1.5],
        "posterior_mean_lower": [-0.1, 1.0, 1.0],
        "posterior_mean_upper": [0.1, 2.0, 2.0],
    }
    diag = Diagnostics.from_predictions(
        formula="y ~ x",
        response_name="y",
        observed=observed,
        predicted=predicted,
    )
    residuals = np.asarray(diag.residuals, dtype=float)
    expected_residuals = np.asarray(observed, dtype=float) - np.asarray(predicted["posterior_mean"], dtype=float)
    assert np.allclose(residuals, expected_residuals), "Residuals should equal observed minus predicted mean."
    assert diag.metrics["n_obs"] == pytest.approx(3.0), "n_obs should equal the number of observations."
    assert diag.metrics["mae"] == pytest.approx(np.mean(np.abs(expected_residuals))), "MAE should equal mean absolute residual."
    assert diag.metrics["rmse"] == pytest.approx(np.sqrt(np.mean(expected_residuals**2))), "RMSE should equal square root of mean squared residual."
    assert diag.metrics["bias"] == pytest.approx(np.mean(expected_residuals)), "Bias should equal mean residual."
    y = np.asarray(observed, dtype=float)
    sst = np.sum((y - y.mean()) ** 2)
    sse = np.sum((y - np.asarray(predicted["posterior_mean"], dtype=float)) ** 2)
    assert diag.metrics["r_squared"] == pytest.approx(1.0 - sse / sst), "R-squared should match one minus SSE over SST."
