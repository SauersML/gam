"""``gamfit.topology``: racing candidate topologies and stacking their predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import gamfit
from gamfit.smooth import BSpline, Duchon
from gamfit.topology import select_topology, stack_topologies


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
        data, "y ~ s(theta, bs=auto)", {"coarse": BSpline(knots=2), "circle": "circle"}
    )
    assert {c.name for c in race.ranked} == {"coarse", "circle"}


def test_a_named_candidate_that_does_not_fit_the_covariates_is_a_failure() -> None:
    race = select_topology(_ring(), "y ~ s(theta, bs=auto)", ["circle", "euclidean", "torus"])
    (failure,) = race.failures
    assert (failure.name, failure.stage, failure.error) == ("torus", "assembly", None)
    assert "takes 2 column(s), and the bs=auto term has 1 (theta)" in failure.message


def test_a_race_without_a_fit_raises_and_says_why() -> None:
    with pytest.raises(gamfit.topology.TopologySelectionError, match="torus .assembly.") as info:
        select_topology(_ring(), "y ~ s(theta, bs=auto)", ["torus", "sphere"])
    assert [failure.name for failure in info.value.failures] == ["torus", "sphere"]


def test_a_race_of_smooths_and_named_topologies() -> None:
    """A period in the term is for the closed topologies: the flat candidate stays open."""
    period = 2.0 * np.pi
    race = select_topology(
        _ring(),
        f"y ~ s(theta, bs=auto, period={period})",
        {"ring": "circle", "coarse": BSpline(knots=5, period=period), "flat": Duchon(centers=9)},
    )
    assert race.failures == ()
    models = {c.name: c.model for c in race.ranked}
    ends = pd.DataFrame({"theta": [0.0, period]})
    for name, model in models.items():
        start, stop = np.asarray(model.predict(ends), dtype=float)
        assert (abs(start - stop) < 1e-9) == (name != "flat")


@pytest.mark.parametrize(
    ("candidates", "error", "match"),
    [
        (["s1", "circle"], ValueError, "unknown variant `s1`, expected one of `euclidean`"),
        (["circle", "circle"], ValueError, "have the name"),
        (["circle"], ValueError, "at least two"),
        ([], ValueError, "at least two"),
        ([BSpline(), "circle"], TypeError, "needs a name"),
    ],
)
def test_candidates_that_make_no_race_are_refused(candidates, error, match) -> None:
    with pytest.raises(error, match=match):
        select_topology(_ring(), "y", candidates)


def test_a_race_needs_a_term_to_fill() -> None:
    with pytest.raises(ValueError, match="needs an s.*bs=auto. term"):
        select_topology(_ring(), "y ~ s(theta)", ["circle", "euclidean"])
    with pytest.raises(ValueError, match="bs=auto is the term that select_topology fills"):
        gamfit.fit(_ring(), "y ~ s(theta, bs=auto)")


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
    other = gamfit.fit(_ring().rename(columns={"y": "z"}), "z ~ 1")
    with pytest.raises(ValueError, match="one response, and these have 'y', 'z'"):
        stack_topologies({"flat": model, "other": other}, _ring())
    with pytest.raises(ValueError, match="at least one model"):
        stack_topologies({}, _ring())
