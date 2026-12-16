from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from gamfit._sampling import PosteriorSamples, SamplingConfig


def _draws() -> PosteriorSamples:
    return PosteriorSamples(
        samples=np.asarray(
            [
                [0.0, 10.0, 100.0],
                [2.0, 12.0, 102.0],
                [4.0, 14.0, 104.0],
            ],
            dtype=np.float64,
        ),
        coefficient_names=("intercept", "slope", "curve"),
        mean=np.asarray([2.0, 12.0, 102.0], dtype=np.float64),
        std=np.asarray([1.0, 1.5, 2.0], dtype=np.float64),
        rhat=1.001,
        ess=240.0,
        converged=True,
        method="nuts",
        acceptance_rate=None,
        exact=True,
        covariance_source="conditional",
        model_class="standard",
        family_kind="identity",
        config=SamplingConfig(
            n_samples=3,
            n_warmup=2,
            n_chains=1,
            seed=7,
        ),
    )


def test_the_summary_is_a_table_of_the_coefficients() -> None:
    pytest.importorskip("pandas")
    draws = _draws()
    frame = draws.summary(level=0.9)

    assert list(frame.index) == ["intercept", "slope", "curve"]
    assert list(frame.columns) == ["mean", "std", "lower", "upper"]
    np.testing.assert_array_equal(frame["mean"], draws.mean)
    np.testing.assert_array_equal(frame["std"], draws.std)
    np.testing.assert_array_equal(frame[["lower", "upper"]], draws.interval(0.9))
    np.testing.assert_allclose(frame["lower"], [0.2, 10.2, 100.2])
