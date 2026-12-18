"""One fit and one prediction by gam or pyGAM: fit_python.py TOOL MODEL DIR"""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from models import MODELS

tool, folder = sys.argv[1], Path(sys.argv[3])
model = MODELS[sys.argv[2]]
names = model.columns
train = np.fromfile(folder / "train.bin").reshape(len(names) + 1, -1)
test = np.fromfile(folder / "test.bin").reshape(len(names), -1)

if tool == "gam":
    import gamfit

    def frame(values, labels):
        data = pd.DataFrame(dict(zip(labels, values)))
        if "g" in data:
            data["g"] = "g" + data["g"].astype(int).astype(str)
        return data

    family = {"negbin": "negative-binomial"}.get(model.family, model.family)
    fit_data, new_data = frame(train, [*names, "y"]), frame(test, names)
    start = perf_counter()
    fitted = gamfit.fit(fit_data, model.gam, **{"family": family} | (model.options or {}))
    fit_s = perf_counter() - start
    version = gamfit.__version__
else:
    import pygam

    dist, link = {
        "gaussian": ("normal", "identity"),
        "binomial": ("binomial", "logit"),
        "poisson": ("poisson", "log"),
        "gamma": ("gamma", "log"),
    }[model.family]
    terms = eval(model.pygam, {"s": pygam.s, "te": pygam.te, "f": pygam.f})
    fitted = pygam.GAM(terms, distribution=dist, link=link)
    fit_data, new_data = np.ascontiguousarray(train[:-1].T), np.ascontiguousarray(test.T)
    start = perf_counter()
    if tool == "pygam_grid":
        fitted.gridsearch(fit_data, train[-1], progress=False)
    else:
        fitted.fit(fit_data, train[-1])
    fit_s = perf_counter() - start
    version = pygam.__version__

start = perf_counter()
pred = fitted.predict(new_data)
if hasattr(pred, "survival_at"):  # the chance of someone aged 50 to see 70
    pred = np.divide(*np.asarray(pred.survival_at([70.0, 50.0])).T)
pred = np.asarray(pred, dtype=float)
predict_s = perf_counter() - start
pred.tofile(folder / "pred.bin")
(folder / "out.json").write_text(json.dumps({"fit_s": fit_s, "predict_s": predict_s, "version": version}))
