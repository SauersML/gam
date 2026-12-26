"""A forecast can be made for a history that was never in the training
cohort, a history cut at an assessment time forecasts what was known then,
the predictive PIT carries the censored tail, and one formula per mark gives
each mark its own terms. All through the public Python API
(``docs/event-history.md``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import gamfit


def _simulate(n: int, follow_up: float, rates: dict[str, float], seed: int):
    """Constant-hazard competing risks: a once-only ``disease`` and a
    terminal ``death`` with the given rates, a standard-normal score ``g``
    that carries nothing, and administrative censoring at ``follow_up``."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(n)
    ids, times, marks, exits = [], [], [], []
    for i in range(n):
        t, at_risk, exit_ = 0.0, {"disease": True}, follow_up
        while True:
            total = rates["death"] + (rates["disease"] if at_risk["disease"] else 0.0)
            t -= np.log(rng.uniform()) / total
            if t >= follow_up:
                break
            if rng.uniform() * total < rates["death"]:
                ids.append(f"s{i}"), times.append(t), marks.append("death")
                exit_ = t
                break
            ids.append(f"s{i}"), times.append(t), marks.append("disease")
            at_risk["disease"] = False
        exits.append(exit_)
    subjects = pd.DataFrame({"id": [f"s{i}" for i in range(n)], "entry": 0.0, "exit": exits})
    events = pd.DataFrame({"id": ids, "time": times, "mark": marks})
    covariates = pd.DataFrame({"id": [f"s{i}" for i in range(n)], "start": 0.0, "g": g})
    return subjects, events, covariates


MARKS = {"disease": "once", "death": "terminal"}


def test_a_reloaded_predictor_forecasts_what_its_fit_forecasts(tmp_path) -> None:
    subjects, events, covariates = _simulate(150, 4.0, {"disease": 0.25, "death": 0.15}, seed=5)
    model = gamfit.fit_event_history(subjects, events, covariates, "g", marks=MARKS)
    path = tmp_path / "predictor.json"
    model.save(path)
    loaded = gamfit.load(path)
    assert isinstance(loaded, gamfit.EventHistoryPredictor)
    assert (loaded.mark_kinds, loaded.covariate_names, loaded.rank) == (MARKS, ["g"], model.rank)
    history = (0.0, 2.0, [(1.0, "disease")], {"g": 0.3}, [3.0, 5.0])
    for here, there in [
        (model.forecast_history(*history), loaded.forecast_history(*history)),
        (model.population_forecast({"g": 0.3}, 0.0, [2.0]), loaded.population_forecast({"g": 0.3}, 0.0, [2.0])),
    ]:
        assert np.all(here["survival_sd"] > 0.0), "a forecast carries its posterior spread"
        assert here.keys() == there.keys()
        for name in here:
            np.testing.assert_array_equal(there[name], here[name])


def test_constant_rates_need_no_covariate_table() -> None:
    subjects, events, _ = _simulate(150, 4.0, {"disease": 0.25, "death": 0.15}, seed=5)
    model = gamfit.fit_event_history(subjects, events, marks=MARKS)
    alive = float((subjects["exit"] - subjects["entry"]).sum())
    onset = events[events["mark"] == "disease"].set_index("id")["time"]
    healthy = float(subjects.set_index("id")["exit"].combine(onset, min, fill_value=np.inf).sum())
    counts = events["mark"].value_counts()
    expected = [counts["disease"] / healthy, counts["death"] / alive]
    assert model.rank == 0
    np.testing.assert_allclose(model.baseline_rates({}, [1.0])[0], expected, rtol=0.03)


def test_forecast_history_matches_the_training_subject_and_is_prefix_invariant() -> None:
    subjects, events, covariates = _simulate(250, 4.0, {"disease": 0.25, "death": 0.15}, seed=3)
    model = gamfit.fit_event_history(subjects, events, covariates, "g", marks=MARKS)
    # A subject censored alive at the end of follow-up, with a disease event.
    alive = set(subjects.loc[subjects["exit"] == 4.0, "id"])
    diseased = set(events.loc[events["mark"] == "disease", "id"])
    sid = sorted(alive & diseased)[0]
    own = events[events["id"] == sid]
    history = [(float(t), str(m)) for t, m in zip(own["time"], own["mark"])]
    g = float(covariates.loc[covariates["id"] == sid, "g"].iloc[0])
    horizons = [5.0, 6.0]
    training = model.forecast(sid, horizons=horizons)
    standalone = model.forecast_history(0.0, 4.0, history, {"g": g}, horizons)
    np.testing.assert_allclose(standalone["survival"], training["survival"], rtol=1e-10)
    np.testing.assert_allclose(standalone["expected_counts"], training["expected_counts"], rtol=1e-10, atol=1e-14)
    # Once diseased, the disease's first-occurrence probability is zero.
    assert np.all(standalone["expected_counts"][:, 0] == 0.0)
    # Cut before the disease: the forecast is what was known at the cutoff,
    # whatever was appended later.
    disease_time = history[0][0]
    cutoff = 0.5 * disease_time
    early = model.forecast_history(0.0, 4.0, history, {"g": g}, [cutoff + 1.0], cutoff=cutoff)
    without = model.forecast_history(0.0, cutoff, [], {"g": g}, [cutoff + 1.0])
    np.testing.assert_allclose(early["survival"], without["survival"], rtol=1e-12)
    np.testing.assert_allclose(early["expected_counts"], without["expected_counts"], rtol=1e-12)
    assert early["expected_counts"][0, 0] > 0.0, "before its disease the subject is at risk of it"
    # A cutoff past the exit would fabricate follow-up.
    try:
        model.forecast_history(0.0, 4.0, history, {"g": g}, [6.0], cutoff=5.0)
    except Exception as error:  # noqa: BLE001 - the binding's error type is not part of the contract
        assert "after the exit" in str(error)
    else:
        raise AssertionError("a cutoff after the exit must be refused")


def test_pit_carries_the_censored_tail_and_the_distance_is_censor_aware() -> None:
    # Heavy censoring: a death rate of 0.1 over one unit of follow-up leaves
    # about ninety percent of the subjects censored. The event PITs alone are
    # then uniform on [0, 1 − e^{−0.1}], and comparing them to the uniform
    # law on [0, 1] would flag a correctly specified model.
    subjects, events, covariates = _simulate(400, 1.0, {"disease": 0.0, "death": 0.1}, seed=8)
    model = gamfit.fit_event_history(subjects, events, covariates, "1", marks=MARKS)
    pits = model.pit("s0")
    assert pits["pit"].shape == pits["observed"].shape == pits["time"].shape
    assert len(pits["marks"]) == len(pits["pit"])
    if subjects.loc[0, "exit"] == 1.0:
        assert not pits["observed"][-1] and pits["marks"][-1] == []
    else:
        assert pits["observed"][-1] and pits["marks"][-1] == ["death"]
    summary = model.pit_distance()
    assert summary["spells"] == 400
    assert 0 < summary["events"] < 100
    assert summary["distance"] < 0.12, summary
    # The event-only Kolmogorov–Smirnov distance sits at its censoring floor.
    event_pits = np.concatenate(
        [model.pit(f"s{i}")["pit"][model.pit(f"s{i}")["observed"]] for i in range(400)]
    )
    n = len(event_pits)
    grid = np.sort(event_pits)
    event_only = max(np.max(np.arange(1, n + 1) / n - grid), np.max(grid - np.arange(n) / n))
    assert event_only > 0.8, event_only


def test_one_formula_per_mark_gives_each_mark_its_own_terms() -> None:
    subjects, events, covariates = _simulate(200, 3.0, {"disease": 0.3, "death": 0.1}, seed=5)
    model = gamfit.fit_event_history(subjects, events, covariates, ["g", "1"], marks=MARKS)
    assert len(model.coefficients("disease")) == 2
    assert len(model.coefficients("death")) == 1
    try:
        gamfit.fit_event_history(subjects, events, covariates, ["g"] * 3, marks=MARKS)
    except Exception as error:  # noqa: BLE001
        assert "one per mark" in str(error)
    else:
        raise AssertionError("three formulas for two marks must be refused")


def test_risk_set_centring_reads_the_baseline_as_the_incidence_among_those_at_risk() -> None:
    # Two first-occurrence marks sharing one frailty: a frailty is identified
    # across marks, not within one, where a baseline free to follow time
    # already explains the only signature it has.
    rng = np.random.default_rng(11)
    n, follow_up = 400, 5.0
    ids, times, marks, exits = [], [], [], []
    for i in range(n):
        frailty = rng.normal()
        at_risk = {"a": True, "b": True}
        rate = {"a": np.exp(-1.3 + 0.9 * frailty), "b": np.exp(-1.5 + 0.8 * frailty)}
        t = 0.0
        while True:
            total = sum(rate[m] for m in ("a", "b") if at_risk[m])
            if total <= 0:
                break
            t -= np.log(rng.uniform()) / total
            if t >= follow_up:
                break
            live = [m for m in ("a", "b") if at_risk[m]]
            mark = live[0] if len(live) == 1 else (
                "a" if rng.uniform() * total < rate["a"] else "b"
            )
            ids.append(f"s{i}"), times.append(t), marks.append(mark)
            at_risk[mark] = False
        exits.append(follow_up)
    subjects = pd.DataFrame({"id": [f"s{i}" for i in range(n)], "entry": 0.0, "exit": exits})
    events = pd.DataFrame({"id": ids, "time": times, "mark": marks})
    covariates = pd.DataFrame({"id": [f"s{i}" for i in range(n)], "start": 0.0, "x": 0.0})
    kinds = {"a": "once", "b": "once"}

    prior = gamfit.fit_event_history(subjects, events, covariates, "s(time)", marks=kinds)
    centred = gamfit.fit_event_history(
        subjects, events, covariates, "s(time)", marks=kinds, reference_profiles=[0]
    )
    assert prior.reference_refinements.size == 0, "the default centring refreshes no normaliser"
    assert prior.reference_certificate is None
    assert centred.reference_refinements.size >= 1
    assert centred.reference_masks >= 1
    # The certificate is in posterior standard deviations, within the documented
    # default tolerance (docs/event-history.md: 0.05).
    assert centred.reference_certificate is not None and 0.0 <= centred.reference_certificate <= 0.05
    assert centred.rank > 0, "this fixture must exercise a nontrivial latent normaliser"

    # The empirical hazard of mark "a" among those still at risk for it, in
    # bins of one time unit, against the fitted baseline read through the
    # population forecast at the same times.
    bins = 5
    width = follow_up / bins
    stop = {f"s{i}": follow_up for i in range(n)}
    for sid, t, m in zip(ids, times, marks):
        if m == "a":
            stop[sid] = min(stop[sid], t)
    empirical = []
    for b in range(bins):
        left, right = b * width, (b + 1) * width
        exposure = sum(max(min(stop[f"s{i}"], right) - left, 0.0) for i in range(n))
        count = sum(1 for t, m in zip(times, marks) if m == "a" and left <= t < right)
        empirical.append(count / exposure)
    assert empirical[-1] < 0.85 * empirical[0], f"the risk set must be visibly selected: {empirical}"

    # Read the baseline itself. Conditioning a population forecast on all
    # once-only diseases being absent does not estimate a single mark's
    # marginal hazard among everyone still at risk for that mark.
    times = [(b + 0.5) * width for b in range(bins)]
    fitted = centred.baseline_rates({"x": 0.0}, times)[:, 0]
    prior_fitted = prior.baseline_rates({"x": 0.0}, times)[:, 0]
    for b in range(bins):
        assert abs(fitted[b] - empirical[b]) / empirical[b] < 0.45, (
            f"bin {b}: risk-set centred {fitted[b]} against empirical {empirical[b]}"
        )
    assert prior_fitted[-1] > fitted[-1], (
        f"the prior's centring sits above the late risk set's rate: {prior_fitted} vs {fitted}"
    )


def test_a_measured_mark_moves_the_risk_of_the_diagnosis_it_goes_together_with(tmp_path) -> None:
    # A constant frailty z drives a diagnosis and a laboratory value read once a year.
    rng = np.random.default_rng(4)
    n, follow_up = 150, 4.0
    z = rng.standard_normal(n)
    onset = rng.exponential(1.0 / np.exp(-1.8 + z))
    ids = np.array([f"s{i}" for i in range(n)])
    sick = onset < follow_up
    read = np.tile(np.arange(follow_up), n)
    value = 50.0 + 4.0 * np.repeat(z, len(read) // n) + 3.0 * rng.standard_normal(len(read))
    subjects = pd.DataFrame({"id": ids, "entry": 0.0, "exit": follow_up})
    events = pd.concat([
        pd.DataFrame({"id": ids[sick], "time": onset[sick], "mark": "diagnosis"}),
        pd.DataFrame({"id": np.repeat(ids, len(read) // n), "time": read, "mark": "lab", "value": value}),
    ]).astype({"value": "Float64"})  # empty cells are pandas.NA
    covariates = pd.DataFrame({"id": ids, "start": 0.0})
    kinds = {"diagnosis": "once", "lab": "measured"}
    model = gamfit.fit_event_history(subjects, events, covariates, "1", marks=kinds)
    assert model.mark_kinds == kinds and model.rank >= 1
    assert abs(model.measurement_noise["lab"] - 3.0) < 0.5, model.measurement_noise
    assert abs(model.baseline_rates({}, [1.0])[0, 1] - 50.0) < 1.5

    def risk(predictor, values):
        history = [(float(year), "lab", lab) for year, lab in enumerate(values)]
        return predictor.forecast_history(0.0, 2.0, history, {}, [4.0])["expected_counts"][0]

    low, unread, high = (risk(model, values) for values in ([42.0, 43.0], [], [58.0, 57.0]))
    assert low[0] < 0.7 * unread[0] and high[0] > 1.4 * unread[0], (low, unread, high)
    assert low[1] == unread[1] == high[1] == 0.0, "a measured mark never fires"
    model.save(tmp_path / "predictor.json")
    loaded = gamfit.load(tmp_path / "predictor.json")
    np.testing.assert_array_equal(risk(loaded, [58.0, 57.0]), high)
    for row in [(1.0, "lab"), (1.0, "diagnosis", 2.0)]:
        try:
            model.forecast_history(0.0, 2.0, [row], {}, [4.0])
        except Exception as error:  # noqa: BLE001 - the binding's error type is not part of the contract
            assert "value" in str(error)
        else:
            raise AssertionError(f"{row} must be refused")


def test_what_is_known_at_entry_moves_the_fit_and_every_forecast_4635(tmp_path) -> None:
    # A lasting frailty behind an illness that comes back. Everybody enters at 2 and leaves at 4;
    # the record of two in three is complete from birth, and of the rest only events are known.
    # The frail also get a diagnosis sooner. In some other draws chance hints at a second trait,
    # whose fit takes many minutes.
    rng = np.random.default_rng(7)
    n = 120
    rate = 0.8 * np.exp(rng.standard_normal(n) - 0.5)
    times = [np.sort(rng.uniform(0.0, 4.0, rng.poisson(4.0 * r))) for r in rate]
    ids = [f"s{i}" for i in range(n)]
    start = [None if i % 3 == 2 else 0.0 for i in range(n)]
    subjects = pd.DataFrame({"id": ids, "entry": 2.0, "exit": 4.0, "history_start": start})
    diagnosed = rng.exponential(1.0 / (0.2 * rate))
    records = [[(float(t), "illness") for t in times[i]] + [(float(diagnosed[i]), "diagnosis")] * int(diagnosed[i] < 4.0) for i in range(n)]
    events = pd.DataFrame([(sid, *event) for sid, own in zip(ids, records) for event in own], columns=["id", "time", "mark"])
    model = gamfit.fit_event_history(subjects, events, marks={"illness": "recurrent", "diagnosis": "once"})
    assert model.rank > 0, model.rank_path
    path = tmp_path / "predictor.json"
    model.save(path)
    loaded = gamfit.load(path)

    # A training subject's own forecast is the one its records give, here and reloaded.
    for i in range(6):
        training = model.forecast(f"s{i}", [5.0])
        for predictor in (model, loaded):
            own = predictor.forecast_history(2.0, 4.0, records[i], {}, [5.0], history_start=start[i])
            for name in training:
                np.testing.assert_allclose(own[name], training[name], rtol=1e-10)

    def expected(events: list[float], history_start: float | None, mark: str = "illness") -> float:
        marks = [(time, mark) for time in events]
        out = loaded.forecast_history(2.0, 2.001, marks, {}, [4.0], history_start=history_start)
        return float(out["expected_counts"][0, 0])

    nothing_known = expected([], None)
    assert expected([], 0.0) < 0.9 * nothing_known < nothing_known < expected([0.4, 0.9, 1.5, 1.7], 0.0)
    # Without a start of the record a diagnosis counts, and how often somebody was ill does not.
    assert expected([0.4], None, "diagnosis") > nothing_known
    assert expected([0.4, 0.9, 1.5, 1.7], None) == nothing_known
    # Later than the entry, it is no history.
    try:
        expected([], 3.0)
    except Exception as error:  # noqa: BLE001 - the binding's error type is not part of the contract
        assert "history_start" in str(error)
    else:
        raise AssertionError("a record that starts after the entry must be refused")
