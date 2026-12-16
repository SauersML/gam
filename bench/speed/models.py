"""The models of the speed benchmark: one row per model, with its formula for every tool."""

from math import comb
from typing import NamedTuple


class Model(NamedTuple):
    family: str
    truth: str  # a key of simulate.TRUTHS
    covariates: int
    gam: str
    mgcv: str
    pygam: str | None  # None: pyGAM has no such model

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


def spatial(truth: str, d: int, basis: str, k: int) -> tuple[str, Model]:
    """One joint smooth over d components with the same basis and basis size in gam and mgcv."""
    x = ", ".join(f"x{j}" for j in range(1, d + 1))
    gam, mgcv = {
        "thin plate": (f"thinplate({x}, centers={k})", f's({x}, bs = "tp", k = {k})'),
        # The spline that mgcv's m = c(1, 0) stands for: it raises s from 0 to d/2 - 1/2.
        "duchon": (f"duchon({x}, rank={k}, order=0, power={d / 2 - 0.5:g})", f's({x}, bs = "ds", m = c(1, 0), k = {k})'),
        "matern": (f"matern({x}, centers={k})", f's({x}, bs = "gp", m = c(-4, 1), k = {k})'),
    }[basis]
    return f"{truth}, {d}-D {basis} k={k}", Model("binomial", truth, d, f"y ~ {gam}", f"y ~ {mgcv}", None)


def smallest(basis: str, d: int) -> int:
    """The smallest k mgcv takes at its word. Below it, mgcv fits a larger basis than it was asked for."""
    return {"thin plate": comb((d + 1) // 2 + d, d) + 1, "duchon": 2, "matern": d + 2}[basis]


SIZES = (6, 12, 24)
HARD = dict(
    spatial(truth, d, basis, k)
    for truth, d, sizes in (
        ("disease", 16, (24,)), ("one region", 16, (4, *SIZES)), ("one region", 3, SIZES), ("clusters", 16, (24,)),
        ("clusters", 4, SIZES), ("by population", 16, (*SIZES, 50)), ("by latitude", 6, SIZES),
        ("by longitude", 6, SIZES), ("cliff", 16, (24,)),
    )
    for basis in ("thin plate", "duchon", "matern")
    for k in sizes
    if k >= smallest(basis, d)
)  # fmt: skip
for truth in ("fractional", "random walk", "sine"):
    HARD[f"{truth}, 1-D matern"] = Model("gaussian", truth, 1, "y ~ matern(x1)", 'y ~ s(x1, bs = "gp")', None)
for truth in ("demand, 48 rows", "demand, 360 rows"):  # whatever --rows says
    HARD[truth] = Model("gaussian", truth, *additive(4))

MODELS = EVERYDAY | HARD
