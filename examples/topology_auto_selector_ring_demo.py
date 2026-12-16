"""Choose the manifold of a latent coordinate on a synthetic ring."""

from __future__ import annotations

import numpy as np

import gamfit


def main() -> None:
    rng = np.random.default_rng(7)
    n = 180
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    y = (
        1.4 * np.sin(theta)
        - 0.5 * np.cos(2.0 * theta)
        + 0.08 * rng.standard_normal(n)
    )
    data = {"y": y}

    latent = gamfit.smooth.LatentCoord(
        n=n,
        d=1,
        init=((theta + 0.05 * rng.standard_normal(n)) % (2.0 * np.pi)).reshape(-1, 1),
        aux_prior={"u": theta.reshape(-1, 1), "family": "ridge", "strength": "auto"},
    )
    race = gamfit.topology.select_topology(
        data,
        "y ~ s(theta, bs=auto, k=32, period=6.283185307179586)",
        ["euclidean", "circle"],
        latents={"theta": latent},
        family="gaussian",
        score="tk",
    )

    print("winner:", race.winner.name)


if __name__ == "__main__":
    main()
