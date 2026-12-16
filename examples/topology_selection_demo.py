"""Fit a synthetic torus signal with topology auto-selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

import gamfit


def main() -> None:
    rng = np.random.default_rng(17)
    n = 256
    u = rng.uniform(0.0, 2.0 * np.pi, size=n)
    v = rng.uniform(0.0, 2.0 * np.pi, size=n)
    y = np.cos(u + v) + 0.45 * np.sin(2.0 * u) - 0.35 * np.cos(v)
    df = pd.DataFrame({"u": u, "v": v, "y": y + rng.normal(scale=0.12, size=n)})
    # Each candidate fills in `bs=auto`. The periods are for those that close.
    race = gamfit.topology.select_topology(df, "y ~ s(u, v, bs=auto, period=[2*pi, 2*pi])")

    print(f"selected topology: {race.winner.name}")


if __name__ == "__main__":
    main()
