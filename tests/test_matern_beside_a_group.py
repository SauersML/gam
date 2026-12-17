"""A Matern smooth beside a group: the search for its length goes on while its steps still earn something.

On these two tables the last steps of the search were kept short and each lowered the criterion by
less than its own rounding there. Two of them in a row were taken for a standstill, and the fit was
refused although the full step promised more.
"""

from __future__ import annotations

import importlib
from typing import Any

pytest: Any = importlib.import_module("pytest")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("gamfit._rust")

import gamfit


@pytest.mark.parametrize("seed", [1, 4])
def test_a_matern_smooth_beside_a_group_is_fitted(seed: int) -> None:
    rng = np.random.default_rng(seed)
    row = np.arange(200)
    x = (row * 37 % 200) / 199.0
    truth = row % 4 + np.sin(12.0 * x)
    table = pd.DataFrame(
        {"x": x, "g": (row % 4).astype(float), "y": truth + 0.2 * rng.standard_normal(200)}
    )
    model = gamfit.fit(table, "y ~ matern(x, k=12) + group(g)", family="gaussian")
    fitted = np.asarray(model.predict(table), dtype=float)
    assert np.sqrt(np.mean((fitted - truth) ** 2)) < 0.1
