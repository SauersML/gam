"""Smooths of a response that is a point of a manifold.

The fit takes place in the tangent space at the mean of the responses, and every prediction is a
point of the manifold again.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import gamfit

NORTH = np.array([1.0, 0.0, 0.0])


def _on_sphere(directions: np.ndarray) -> np.ndarray:
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def _frames(rows: np.ndarray) -> np.ndarray:
    """The orthonormal 3 x 2 frame nearest to each row of six entries."""
    left, _, right = np.linalg.svd(rows.reshape(-1, 3, 2), full_matrices=False)
    return (left @ right).reshape(-1, 6)


def _composition(logs: np.ndarray) -> np.ndarray:
    parts = np.exp(logs)
    return parts / parts.sum(axis=1, keepdims=True)


CASES = {
    "sphere": (_on_sphere, NORTH),
    "stiefel(k=1)": (_on_sphere, NORTH),
    # Two columns need a logarithm of their own, and every such fit was once refused (#1637).
    "stiefel(k=2)": (_frames, np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])),
    "simplex": (_composition, np.array([0.5, 0.0, -0.5])),
}


def _values(table: dict[str, object], names: list[str]) -> np.ndarray:
    return np.column_stack([np.asarray(table[name], dtype=float) for name in names])


@pytest.mark.parametrize("formula", ["~ s(x)", "~ s(x) + z"])
@pytest.mark.parametrize("geometry", CASES)
def test_a_curve_on_a_manifold_is_recovered_and_read_back(
    geometry: str, formula: str, tmp_path: Path
) -> None:
    project, center = CASES[geometry]
    rng = np.random.default_rng(381)
    x, z = rng.uniform(-1.0, 1.0, (2, 300))
    directions = np.linspace(-1.0, 1.0, center.size) + 0.3
    curve = center + 0.25 * np.sin(2.5 * x)[:, None] * directions
    truth = project(curve)
    noisy = project(curve + 0.05 * rng.standard_normal(curve.shape))
    names = [f"y{j}" for j in range(center.size)]
    data = {"x": x, "z": z, **dict(zip(names, noisy.T))}
    model = gamfit.fit(data, formula, response_geometry=geometry, response_columns=names)

    fitted = _values(model.predict(data, return_type="dict"), names)
    nearest = project(np.log(fitted) if geometry == "simplex" else fitted)
    np.testing.assert_allclose(nearest, fitted, atol=1e-9)
    error = np.sqrt(np.mean((fitted - truth) ** 2))
    assert error < 0.2 * np.sqrt(np.mean((truth - truth.mean(axis=0)) ** 2)), error
    # The wiggles of a smooth and its line have a penalty each, which all coordinates share. Two
    # penalties were once refused here (#381, #967).
    penalties = [p for p in model.summary()["penalties"] if (p["term"] or "").startswith("s(")]
    assert len(penalties) == 2
    assert all(np.isfinite(p["lambda"]) and p["edf"] >= 0.0 for p in penalties)

    # A model of this kind once could not be saved (#2114).
    path = tmp_path / "manifold.gam"
    model.save(path)
    for again in (gamfit.load(path), gamfit.loads(model.dumps())):
        assert type(again) is gamfit.ResponseGeometryModel
        assert again.response_geometry == model.response_geometry
        assert again.response_columns == model.response_columns
        assert again.summary() == model.summary()
        same = _values(again.predict(data, return_type="dict"), names)
        np.testing.assert_allclose(same, fitted, atol=1e-12)


def test_a_fit_on_the_sphere_turns_with_the_sphere() -> None:
    """Each axis once had a smoothing parameter of its own. A turn about the mean mixes a direction
    with many waves and one without, and the curve moved by one degree."""
    rng = np.random.default_rng(20250609)
    x = np.sort(rng.uniform(0.0, 1.0, 900))
    waves, line = 0.5 * np.sin(8.0 * np.pi * x), 0.6 * (x - 0.5)
    angle = np.hypot(waves, line)
    along = np.sinc(angle / np.pi)
    points = np.column_stack([along * waves, along * line, np.cos(angle)])
    points = _on_sphere(points + rng.normal(0.0, 0.03, points.shape))
    names = ["u", "v", "w"]

    def curve(directions: np.ndarray) -> np.ndarray:
        data = {"x": x, **dict(zip(names, directions.T))}
        model = gamfit.fit(
            data, "~ s(x, k=24)", response_geometry="sphere", response_columns=names
        )
        at = {"x": np.linspace(0.02, 0.98, 40)}
        return _values(model.predict(at, return_type="dict"), names)

    half = np.sqrt(0.5)
    turn = np.array([[half, -half, 0.0], [half, half, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(curve(points @ turn.T), curve(points) @ turn.T, atol=1e-3)


def test_one_vector_of_a_stiefel_response_is_a_point_of_the_sphere() -> None:
    """The mean of such vectors was once not found (#2140)."""
    # Only in a small cap is the mean on the sphere known to be unique.
    x = np.linspace(0.0, 1.0, 80)
    noise = np.random.default_rng(2140).normal(0.0, 0.01, (2, 80))
    points = np.column_stack([np.ones(80), 0.2 * np.sin(5.0 * x), 0.2 * x - 0.1])
    points[:, 1:] += noise.T
    points = _on_sphere(points)
    names = ["a", "b", "c"]
    data = {"x": x, **dict(zip(names, points.T))}

    def curve(geometry: str) -> np.ndarray:
        model = gamfit.fit(
            data, "~ s(x)", response_geometry=geometry, response_columns=names
        )
        return _values(model.predict(data, return_type="dict"), names)

    sphere = curve("sphere")
    np.testing.assert_allclose(curve("stiefel(k=1)"), sphere, rtol=0.0, atol=1e-8)
    assert np.abs(sphere - points).max() < 0.05
