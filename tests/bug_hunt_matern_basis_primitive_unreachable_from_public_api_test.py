"""``gamfit.basis.matern_basis`` is public and is the closed-form Matérn kernel."""

import numpy as np

from gamfit.basis import matern_basis


def test_matern_basis_is_the_closed_form_kernel():
    # 1-D Matérn kernel value vs distance, against the standard closed forms
    # (with the sqrt(2*nu) scaling used by the engine, verified numerically).
    d = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    pts = d.reshape(-1, 1)
    ctr = np.array([[0.0]])

    k32 = np.asarray(matern_basis(pts, ctr, length_scale=1.0, nu="3/2"))[:, 0]
    expect32 = (1.0 + np.sqrt(3.0) * d) * np.exp(-np.sqrt(3.0) * d)
    assert np.allclose(k32, expect32, atol=1e-9), (
        f"Matérn 3/2 kernel wrong: got {k32}, expected {expect32}"
    )

    k52 = np.asarray(matern_basis(pts, ctr, length_scale=1.0, nu="5/2"))[:, 0]
    r5 = np.sqrt(5.0) * d
    expect52 = (1.0 + r5 + r5 * r5 / 3.0) * np.exp(-r5)
    assert np.allclose(k52, expect52, atol=1e-9), (
        f"Matérn 5/2 kernel wrong: got {k52}, expected {expect52}"
    )

    # Basic kernel invariants through the public surface.
    x = np.linspace(-2.0, 2.0, 7).reshape(-1, 1)
    gram = np.asarray(matern_basis(x, x, length_scale=0.8, nu="3/2"))
    assert gram.shape == (7, 7)
    assert np.allclose(gram, gram.T, atol=1e-12), "Matérn Gram must be symmetric"
    assert np.allclose(np.diag(gram), 1.0, atol=1e-12), "K(x, x) must be 1"
