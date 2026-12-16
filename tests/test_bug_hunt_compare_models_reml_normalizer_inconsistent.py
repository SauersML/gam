"""``gamfit.compare_models`` reports the scores that each model's own summary reports.

The REML score of a fit carries a normalizer for the null space of its penalty,
``-0.5 * null_dim * ln(2*pi) + 0.5 * null_space_logdet``. The comparison table once added it
where the summary did not, so the two disagreed about the same fit.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import gamfit

# The relative agreement the score paths must reach. A normalizer that one path
# skips has to lie outside it, or these tests cannot tell the paths apart.
SCORE_REL = 1e-9


def _fit_pair() -> tuple["gamfit.Model", "gamfit.Model"]:
    rng = np.random.default_rng(3)
    n = 300
    x = rng.uniform(-3, 3, n)
    y = np.sin(1.5 * x) + rng.normal(scale=0.5, size=n)
    data = dict(y=y, x=x, x2=x**2, x3=x**3, x4=x**4, x5=x**5)
    # Penalized smooth.
    m_smooth = gamfit.fit(data, "y ~ s(x)", family="gaussian")
    # Parametric polynomial. Since the empty-penalty normalization (#2627,
    # 192b2c1ae1) it publishes the same null-space dimension as the smooth, 1 on
    # this fixture.
    m_poly = gamfit.fit(data, "y ~ x + x2 + x3 + x4 + x5", family="gaussian")
    return m_smooth, m_poly


def _compare_scores() -> dict[str, float]:
    m_smooth, m_poly = _fit_pair()
    comparison = gamfit.compare_models([m_smooth, m_poly], names=["smooth", "poly"])
    return {row["name"]: row["reml_score"] for row in comparison["score_table"]}


def test_compare_models_precondition_normalizer_is_resolvable() -> None:
    # Establish the precondition that keeps the consistency test below non-vacuous.
    # Each fit's comparable score carries the Tierney-Kadane normalizer
    # -0.5 * null_dim * ln(2*pi) + 0.5 * null_space_logdet, and that normalizer lies
    # outside the tolerance the paths must agree to, so a path that skipped it would
    # disagree. This used to require different null dimensions (poly 0, smooth >= 1).
    # Since 192b2c1ae1 both fits publish null_dim 1, and the normalizer itself, not a
    # null-dimension gap, is what distinguishes the paths.
    for model in _fit_pair():
        summary = model.summary()
        normalizer = (
            -0.5 * summary.null_dim * math.log(2.0 * math.pi)
            + 0.5 * summary.null_space_logdet
        )
        assert summary.reml_score - summary.raw_reml_score == pytest.approx(
            normalizer, rel=SCORE_REL
        )
        assert abs(normalizer) > SCORE_REL * abs(summary.reml_score)


def test_compare_models_score_matches_model_own_score() -> None:
    # The raw ``reml_score`` that compare_models reports for a model must equal
    # the model's own reported raw score (score_table['reml_score'] ==
    # Summary.reml_score) -- the un-penalised REML/LAML evidence headline path
    # must stay self-consistent regardless of the normalizer.
    m_smooth, m_poly = _fit_pair()
    comparison = gamfit.compare_models([m_smooth, m_poly], names=["smooth", "poly"])
    compare_score = {row["name"]: row["reml_score"] for row in comparison["score_table"]}

    # Both fits carry a resolvable normalizer (see the precondition test), so each
    # assertion catches a path that applies it in only one place. Pre-fix,
    # compare_models added the Tierney-Kadane normalizer (~1.9 nats) that Summary
    # omitted.
    assert compare_score["poly"] == pytest.approx(
        m_poly.summary().reml_score, rel=SCORE_REL
    )
    assert compare_score["smooth"] == pytest.approx(
        m_smooth.summary().reml_score, rel=SCORE_REL
    ), (
        "compare_models score "
        f"{compare_score['smooth']!r} disagrees with the model's own "
        f"reml_score {m_smooth.summary().reml_score!r} (TK normalizer applied "
        "in only one path)"
    )

    # Summary.aic_corrected is the RANKING score, which compare_models exposes
    # as the ``ranking`` ``delta_aic`` (each model's ranking score minus the
    # winner's). So corrected-AIC differences must reproduce the ranking deltas
    # exactly -- the two are on one score.
    ranking = {row["name"]: row for row in comparison["ranking"]}
    aic = {
        "smooth": m_smooth.summary().aic_corrected,
        "poly": m_poly.summary().aic_corrected,
    }
    winner_aic = aic[comparison["winner"]]
    for name in ("smooth", "poly"):
        ranking_delta = ranking[name]["delta_aic"]
        assert ranking_delta == pytest.approx(
            aic[name] - winner_aic, rel=1e-9, abs=1e-9
        ), (
            f"compare_models ranking delta {ranking_delta!r} for {name!r} "
            f"disagrees with the Summary.aic_corrected gap {aic[name] - winner_aic!r}"
        )
