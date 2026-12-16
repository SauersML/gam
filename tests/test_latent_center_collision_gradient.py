"""A latent coordinate that reaches a center must price its design gradient, not panic.

Latent rows move freely during the joint REML search, and data-derived centers
start on latent rows, so `t = c` is reachable on the first evaluation. The design
row's gradient `∂φ(‖t − c‖)/∂t` has norm `|φ'(r)|`:

* a kernel that is C¹ at the origin (`φ'(0⁺) = 0`: Matérn ν ≥ 3/2, the
  two-dimensional order-2 Duchon block `r² log r`) has gradient 0 there, and the
  fit proceeds;
* a kernel with a cone point at the center (Matérn ν = 1/2) has no gradient there,
  and the fit is refused by name when the latent operator is built.
"""

from __future__ import annotations

import importlib
from typing import Any

pytest: Any = importlib.import_module("pytest")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("gamfit._rust")

import gamfit

N = 96


def _fixture() -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(7)
    theta = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    rgb = np.column_stack(
        [0.5 + 0.45 * np.cos(theta), 0.5 + 0.45 * np.sin(theta), rng.uniform(0.0, 1.0, N)]
    )
    y = np.sin(theta) + 0.15 * rng.normal(size=N)
    return pd.DataFrame({"y": y}), theta, rgb


def _fit(formula: str, d: int) -> Any:
    data, theta, rgb = _fixture()
    latent = gamfit.smooth.LatentCoord(
        n=N,
        d=d,
        init="pca" if d == 2 else theta[:, None],
        aux_prior={"u": rgb if d == 2 else theta[:, None]},
    )
    return gamfit.fit(data, formula, latents={"t": latent})


@pytest.mark.parametrize(
    "formula,d",
    [
        ("y ~ s(t, bs='duchon', centers=32)", 2),
        ("y ~ s(t, bs='matern', nu=3/2, centers=12)", 1),
    ],
)
def test_a_c1_latent_kernel_fits_through_a_center_collision(formula: str, d: int) -> None:
    model = _fit(formula, d)
    assert np.isfinite(model.summary().reml_score)


def test_a_cone_point_latent_kernel_is_refused_by_name_not_by_a_panic() -> None:
    with pytest.raises(gamfit.errors.GamfitError, match="cone point") as refusal:
        _fit("y ~ s(t, bs='matern', nu=1/2, centers=12)", 1)
    assert "panicked inside Rust boundary" not in str(refusal.value)


@pytest.mark.parametrize("terms", ["s(t) + s(t, by=w)", "s(t, by=w) + s(t)"])
def test_a_latent_of_two_smooths_is_refused(terms: str) -> None:
    # The search followed the gradient of the first smooth and moved the points of both.
    data, theta, _ = _fixture()
    latent = gamfit.smooth.LatentCoord(
        n=N, d=1, init=theta[:, None], aux_prior={"u": theta[:, None]}
    )
    with pytest.raises(ValueError, match="moves the points of one smooth .* has 2"):
        gamfit.fit(data.assign(w=1.0 + theta), f"y ~ {terms}", latents={"t": latent})


@pytest.mark.parametrize("by", ["w", "g"])
def test_a_latent_smooth_with_a_by_variable_is_refused(by: str) -> None:
    # The gradient left out the factor `w`, or came from the curve of the first level alone.
    data, theta, _ = _fixture()
    data = data.assign(w=1.0 + theta, g=np.where(theta < 3.0, "a", "b"))
    latent = gamfit.smooth.LatentCoord(
        n=N, d=1, init=theta[:, None], aux_prior={"u": theta[:, None]}
    )
    with pytest.raises(ValueError, match="cannot have a by= variable"):
        gamfit.fit(data, f"y ~ s(t, by={by}, bs='duchon')", latents={"t": latent})
