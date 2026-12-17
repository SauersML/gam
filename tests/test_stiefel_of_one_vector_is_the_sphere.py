"""One unit vector is a point of the sphere, so ``stiefel(k=1)`` and ``sphere`` are one model. The
mean on the first was once not found (#2140)."""

import numpy as np

import gamfit


def test_a_stiefel_response_of_one_vector_is_fitted_like_a_sphere() -> None:
    # A curve in a small cap: only there is the mean on the sphere known to be unique.
    x = np.linspace(0.0, 1.0, 80)
    noise = np.random.default_rng(2140).normal(0.0, 0.01, (2, 80))
    points = np.column_stack([np.ones(80), 0.2 * np.sin(5.0 * x), 0.2 * x - 0.1])
    points[:, 1:] += noise.T
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    data = {"x": x, "a": points[:, 0], "b": points[:, 1], "c": points[:, 2]}

    def predicted(geometry: str) -> np.ndarray:
        columns = ["a", "b", "c"]
        model = gamfit.fit(data, "r ~ s(x)", response_geometry=geometry, response_columns=columns)
        table = model.predict({"x": x}, return_type="dict")
        return np.column_stack([table[name] for name in columns])

    sphere, stiefel = predicted("sphere"), predicted("stiefel(k=1)")
    assert sphere.shape == (80, 3)
    np.testing.assert_allclose(np.linalg.norm(sphere, axis=1), 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(sphere, stiefel, rtol=0.0, atol=1e-8)
    assert np.abs(sphere - points).max() < 0.05
