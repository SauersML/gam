"""The models of the speed benchmark: one row per model, with its formula for every tool."""

import csv
from pathlib import Path
from typing import NamedTuple


class Model(NamedTuple):
    family: str
    truth: str  # a key of simulate.TRUTHS
    covariates: int
    gam: str
    mgcv: str | None  # None: the tool has no such model
    pygam: str | None
    rows: int | None = None  # None: as many as --rows says
    options: dict | None = None  # more arguments of gamfit.fit
    last: dict[str, str] | None = None  # its row of hard.tsv, with the last known result

    def has(self, tool: str) -> bool:
        return getattr(self, tool.split("_")[0]) is not None

    @property
    def columns(self) -> list[str]:
        grouped = self.truth in ("groups", "arms")
        return [f"x{j}" for j in range(1, self.covariates + 1 - grouped)] + ["g"] * grouped


def additive(p: int) -> tuple[int, str, str, str]:
    terms = " + ".join(f"s(x{j})" for j in range(1, p + 1))
    return p, f"y ~ {terms}", f"y ~ {terms}", " + ".join(f"s({j})" for j in range(p))


EVERYDAY = {
    "one smooth": Model("gaussian", "additive", *additive(1)),
    "4 smooths": Model("gaussian", "additive", *additive(4)),
    "20 smooths": Model("gaussian", "additive", *additive(20)),
    "logistic, 4 smooths": Model("binomial", "additive", *additive(4)),
    "Poisson, 4 smooths": Model("poisson", "additive", *additive(4)),
    "gamma, 4 smooths": Model("gamma", "additive", *additive(4)),
    "negative binomial, 4 smooths": Model("negbin", "additive", *additive(4)[:3], None),
    "tensor product": Model("gaussian", "surface", 2, "y ~ te(x1, x2)", "y ~ te(x1, x2)", "te(0, 1)"),
    "2-D surface": Model("gaussian", "surface", 2, "y ~ s(x1, x2)", "y ~ s(x1, x2)", None),
    "random intercept": Model(
        "gaussian", "groups", 2, "y ~ s(x1) + group(g)", 'y ~ s(x1) + s(g, bs = "re")', "s(0) + f(1)"
    ),
    "smooth per group": Model(
        "gaussian", "arms", 2, "y ~ s(x1, by=g)", "y ~ g + s(x1, by = g)",
        'te(0, 1, dtype=["numerical", "categorical"])',
    ),
}  # fmt: skip


def hard(row: dict[str, str]) -> tuple[str, Model]:
    """A row of hard.tsv: one smooth over all covariates, with the same basis, kernel and k in gam and mgcv."""
    truth, basis, k, d, rows = row["truth"], row["basis"], row["k"], int(row["covariates"]), int(row["rows"])
    if basis == "additive":
        return truth, Model("gaussian", truth, *additive(d), rows, last=row)
    x = ", ".join(f"x{j}" for j in range(1, d + 1))
    # The spline that mgcv's m = c(1, 0) stands for: it raises s from 0 to d/2 - 1/2.
    duchon = "duchon({}, rank={}, order=0, power={:g})".format
    gam, mgcv, options = {
        "thin plate": (f"thinplate({x}, centers={k})", f's({x}, bs = "tp", k = {k})', None),
        "duchon": (duchon(x, k, d / 2 - 0.5), f's({x}, bs = "ds", m = c(1, 0), k = {k})', None),
        "matern": (f"matern({x}, centers={k})", f's({x}, bs = "gp", m = c(-4, 1), k = {k})', None),
        "marginal slope": (slope := duchon(x[4:], k, (d - 1) / 2 - 0.5), "", {
            "family": "bernoulli-marginal-slope", "z_column": "x1", "slope_formula": slope, "scale_dimensions": True,
        }),
    }[basis]  # fmt: skip
    if row["link"]:
        gam += f" + link(type={row['link']})"
        basis += f" {row['link']}"
    mgcv = None if row["mgcv_k"] == "none" else f"y ~ {mgcv}"
    family = "gaussian" if d == 1 else "binomial"
    name = f"{truth}, {d}-D {basis} k={k}, {rows:,} rows"
    return name, Model(family, truth, d, f"y ~ {gam}", mgcv, None, rows, options, row)


with open(Path(__file__).with_name("hard.tsv")) as table:
    HARD = dict(map(hard, csv.DictReader(table, delimiter="\t")))

MODELS = EVERYDAY | HARD
