"""``PosteriorSamples.method`` names the sampler that ran: the closed form of a
Gaussian-identity fit is ``laplace``, and every other unconstrained GLM is ``hmc``.
The closed form's constant ``rhat`` and ``ess`` must not be read as measured.
"""

from __future__ import annotations

import importlib
from typing import Any

pytest: Any = importlib.import_module("pytest")
np = pytest.importorskip("numpy")
pytest.importorskip("gamfit._rust")

import gamfit


def _sample(family: str) -> Any:
    rng = np.random.default_rng(5)
    n = 400
    x = np.linspace(0.0, 1.0, n)
    eta = 1.5 * np.sin(2.0 * np.pi * x)
    response = {
        "gaussian": eta + 0.3 * rng.standard_normal(n),
        "binomial-logit": (rng.random(n) < 1.0 / (1.0 + np.exp(-eta))).astype(float),
        "poisson": rng.poisson(np.exp(0.8 + eta)).astype(float),
    }[family]
    data = {"x": x, "y": response}
    model = gamfit.fit(data, "y ~ s(x)", family=family)
    return model.sample(data, seed=3, samples=800)


@pytest.mark.parametrize(
    ("family", "method", "exact"),
    [("gaussian", "laplace", False), ("binomial-logit", "hmc", True), ("poisson", "hmc", True)],
)
def test_method_names_the_sampler_that_ran(family: str, method: str, exact: bool) -> None:
    posterior = _sample(family)
    assert (posterior.method, posterior.is_exact) == (method, exact)
    if method == "laplace":
        assert (posterior.rhat, posterior.ess) == (1.0, posterior.n_draws)
        assert posterior.acceptance_rate is None
    else:
        assert posterior.rhat != 1.0
        assert 0.0 < posterior.acceptance_rate <= 1.0
