"""``gamfit.topology``: racing candidate topologies and stacking their predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import gamfit
from gamfit.topology import (
    Circle,
    Cylinder,
    EuclideanPatch,
    Sphere,
    Torus,
    select_topology,
    stack_topologies,
)


def _ring(n: int = 120, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    y = np.sin(theta) + 0.4 * np.cos(2.0 * theta) + rng.normal(0.0, 0.1, n)
    return pd.DataFrame({"y": y, "theta": theta})


def test_a_response_name_races_every_column_the_fit_does_not_use() -> None:
    data = _ring().assign(w=1.0)
    race = select_topology(data, "y", weights="w")
    # One covariate is left, so only the one-dimensional defaults are candidates.
    assert {c.name for c in race.ranked} == {"euclidean", "circle"}
    assert race.failures == ()
    assert race.winner is race.ranked[0]
    assert race.ranked[0].score <= race.ranked[1].score
    for candidate in race.ranked:
        assert "w" not in candidate.model.formula
        assert candidate.n_obs == len(data)
        assert np.isfinite(candidate.model.predict(data)).all()


def test_a_formula_race_reads_only_its_own_columns() -> None:
    data = _ring().assign(when=pd.Timestamp("2026-01-01"))
    race = select_topology(
        data, "y ~ s(theta, type=AUTO)", [("coarse", Circle(n_knots=6)), Circle(n_knots=12)]
    )
    assert {c.name for c in race.ranked} == {"coarse", "circle"}


def test_a_named_candidate_that_does_not_fit_the_covariates_is_a_failure() -> None:
    race = select_topology(_ring(), "y ~ s(theta, type=AUTO)", ["circle", "euclidean", "torus"])
    (failure,) = race.failures
    assert (failure.name, failure.stage, failure.error) == ("torus", "assembly", None)
    assert "2-D covariate" in failure.message


def test_a_race_without_a_fit_raises_and_says_why() -> None:
    with pytest.raises(gamfit.topology.TopologySelectionError, match="torus .assembly.") as info:
        select_topology(_ring(), "y ~ s(theta, type=AUTO)", ["torus", "sphere"])
    assert [failure.name for failure in info.value.failures] == ["torus", "sphere"]


@pytest.mark.parametrize(
    ("candidate", "error", "match"),
    [
        ("s1", ValueError, "unknown topology 's1'; known: euclidean, circle"),
        (Circle(shape_constraint="convex"), ValueError, "takes no by= or shape_constraint="),
        # The race places its own centers, so given ones cannot be honoured.
        (EuclideanPatch(d=1, centers=np.zeros((4, 1))), TypeError, "without explicit centers"),
        (gamfit.smooth.Matern(), TypeError, "this Matern cannot be a topology candidate"),
        (("circle", "circle"), TypeError, "not str"),
    ],
)
def test_a_candidate_the_race_cannot_honour_is_refused(candidate, error, match) -> None:
    with pytest.raises(error, match=match):
        select_topology(_ring(), "y", [candidate, "circle"])


@pytest.mark.parametrize("make", [Circle, Cylinder, Torus, Sphere, EuclideanPatch])
@pytest.mark.parametrize("double_penalty", [None, True, False])
def test_a_candidate_keeps_its_null_space_penalty_choice(make, double_penalty) -> None:
    topology = make(double_penalty=double_penalty)
    assert gamfit.topology._candidate(topology)["topology"]["double_penalty"] is double_penalty
    assert topology.to_rust_descriptor().get("double_penalty") is double_penalty


def test_only_comparable_scores_are_offered() -> None:
    # BIC is no evidence, and dividing by a candidate's own effective dimension lets a
    # shared constant reverse the race (#4556).
    with pytest.raises(ValueError, match="score must be one of: 'reml', 'laml', 'tk'"):
        select_topology(_ring(), "y", score="bic")
    with pytest.raises(ValueError, match="score_scale must be one of"):
        select_topology(_ring(), "y", score_scale="per_effective_dim")


def test_a_stack_favours_the_model_that_predicts_the_held_out_rows() -> None:
    train, holdout, new = _ring(), _ring(seed=4), _ring(n=7, seed=5)
    models = {
        "flat": gamfit.fit(train, "y ~ 1"),
        "ring": gamfit.fit(train, "y ~ s(theta, bs=cyclic, k=12)"),
    }
    stack = stack_topologies(models, holdout)
    assert sum(stack.weights.values()) == pytest.approx(1.0)
    assert stack.weights["ring"] > 0.9
    expected = sum(
        weight * np.asarray(models[name].predict(new)) for name, weight in stack.weights.items()
    )
    np.testing.assert_allclose(stack.predict(new), expected, rtol=1e-12)


def test_a_stack_needs_labelled_rows_and_a_model() -> None:
    model = gamfit.fit(_ring(), "y ~ 1")
    with pytest.raises(ValueError, match="'y' not found in the held-out rows"):
        stack_topologies({"flat": model}, _ring()[["theta"]])
    with pytest.raises(ValueError, match="at least one model"):
        stack_topologies({}, _ring())
