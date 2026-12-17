"""One example of each main smooth term."""

import numpy as np
import pandas as pd

import gamfit

rng = np.random.default_rng(0)
n = 600
data = pd.DataFrame(rng.uniform(0, 1, (n, 3)), columns=["x", "z", "w"])
data["hour"] = rng.uniform(0, 24, n)
data["lat"], data["lon"] = np.degrees(np.arcsin(rng.uniform(-1, 1, n))), rng.uniform(-180, 180, n)
data["site"] = rng.choice(["A", "B", "C"], n)
noise = rng.normal(0, 0.1, n)

models = {
    "s(x)": np.sin(6 * data.x),
    "s(x, shape=monotone_increasing)": np.sqrt(data.x),
    "s(x, by=site)": np.sin(6 * data.x) * (data.site == "A"),
    "cyclic(hour, period=24)": np.cos(2 * np.pi * data.hour / 24),
    "te(x, z)": np.sin(6 * data.x) * data.z,
    "matern(x, z)": np.exp(-8 * ((data.x - 0.5) ** 2 + (data.z - 0.5) ** 2)),
    "duchon(x, z, w)": np.sin(4 * data.x) + data.z * data.w,
    "sphere(lat, lon)": np.cos(np.radians(data.lat)),
}
for term, signal in models.items():
    data["y"] = signal + noise
    model = gamfit.fit(data, f"y ~ {term}")
    error = np.sqrt(np.mean((model.predict(data) - signal) ** 2))
    print(f"{term:32s} edf={model.edf_total:5.1f}  error against the truth={error:.3f}")
