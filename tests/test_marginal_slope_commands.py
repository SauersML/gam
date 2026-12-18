"""Marginal-slope models through the ``gam`` program: fit, save and predict."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import numpy as np
import pytest

WARP = "1 + linkwiggle(internal_knots=6)"
FRAILTY = ["--frailty-kind", "gaussian-shift", "--frailty-sd", "0.3"]


def gam(program: str, *arguments: object) -> None:
    done = subprocess.run([program, *map(str, arguments)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]


def write(path: Path, **columns: np.ndarray) -> Path:
    with open(path, "w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(columns)
        rows.writerows(zip(*(column.tolist() for column in columns.values())))
    return path


def read(path: Path, name: str) -> np.ndarray:
    with open(path, newline="") as file:
        return np.array([float(row[name]) for row in csv.DictReader(file)])


def lives(rng: np.random.Generator, z: np.ndarray, effect: np.ndarray) -> dict[str, np.ndarray]:
    """A disease by the age of 60, and the ages at entry and exit, for a score ``z``."""
    entry = rng.uniform(40.0, 50.0, z.size)
    hazard = 0.04 * np.exp(0.06 * (entry - 45.0) + effect)
    death, end = rng.exponential(1.0 / hazard), rng.uniform(3.0, 10.0, z.size)
    disease = rng.uniform(size=z.size) < -np.expm1(-hazard * (60.0 - entry))
    return {
        "z": z,
        "disease": disease.astype(int),
        "entry": entry,
        "exit": entry + np.minimum(death, end),
        "event": (death < end).astype(int),
    }


@pytest.fixture(scope="module")
def cohort(tmp_path_factory: pytest.TempPathFactory) -> Path:
    rng = np.random.default_rng(42)
    z, bmi = rng.normal(size=300), rng.normal(22.0, 3.0, 300)
    z = (z - z.mean()) / z.std()
    columns = lives(rng, z, 0.5 * z + 0.1 * z * np.abs(z) + 0.02 * (bmi - 25.0))
    return write(tmp_path_factory.mktemp("cohort") / "cohort.csv", bmi=bmi, **columns)


@pytest.mark.parametrize(
    "response, slope, options",
    [
        ("disease", "1", []),
        ("disease", WARP, []),
        ("disease", "1", FRAILTY),
        ("disease", WARP, FRAILTY),
        ("Surv(entry, exit, event)", "1", []),
        ("Surv(entry, exit, event)", WARP, []),
        ("Surv(entry, exit, event)", "1", FRAILTY),
    ],
)
def test_a_saved_model_predicts(
    gam_program: str, cohort: Path, tmp_path: Path, response: str, slope: str, options: list[str]
) -> None:
    model, out = tmp_path / "model.gam", tmp_path / "out.csv"
    survival = response.startswith("Surv")
    if survival:
        options = ["--survival-likelihood", "marginal-slope", *options]
    options = ["--z-column", "z", "--slope-formula", slope, *options]
    gam(gam_program, "fit", cohort, f"{response} ~ s(bmi)", *options, "--out", model)
    gam(gam_program, "predict", model, cohort, "--out", out)
    predicted = read(out, "survival_prob" if survival else "mean")
    assert predicted.size == 300 and np.all((0.0 <= predicted) & (predicted <= 1.0))
    along = np.corrcoef(predicted, read(cohort, "z"))[0, 1]
    assert along < -0.3 if survival else along > 0.5, along


@pytest.mark.parametrize("likelihood", ["latent", "latent-binary"])
def test_a_survival_model_with_frailty_predicts_and_draws(
    gam_program: str, cohort: Path, tmp_path: Path, likelihood: str
) -> None:
    """Both give the probability of a failure between ``entry`` and ``exit``, with a band inside
    [0, 1], and new lives fail as often as the plug-in probability says."""
    model, out, draws = (tmp_path / name for name in ("model.gam", "out.csv", "draws.csv"))
    gam(
        gam_program, "fit", cohort, "Surv(entry, exit, event) ~ z + bmi",
        "--survival-likelihood", likelihood, "--frailty-kind", "hazard-multiplier",
        "--frailty-sd", "0.5", "--hazard-loading", "full", "--baseline-target", "gompertz",
        "--out", model,
    )
    band = ["--uncertainty", "--covariance-mode", "conditional"]
    gam(gam_program, "predict", model, cohort, *band, "--out", out)
    point = "survival_prob" if likelihood == "latent" else "mean"
    names = (point, f"{point}_plugin", "mean_lower", "mean_upper")
    mean, plugin, lower, upper = (read(out, name) for name in names)
    assert np.all((0.0 <= lower) & (lower < mean) & (mean < upper) & (upper <= 1.0))
    if likelihood == "latent":
        np.testing.assert_allclose(read(out, "failure_prob"), 1.0 - mean, rtol=0, atol=1e-12)
        plugin = 1.0 - plugin

    gam(gam_program, "generate", model, cohort, "--n-draws", 2000, "--seed", 7, "--out", draws)
    lives = read(draws, "value").reshape(2000, 300)
    assert set(np.unique(lives)) == {0.0, 1.0}
    error = np.sqrt(plugin * (1.0 - plugin) / 2000.0)
    assert np.all(np.abs(lives.mean(axis=0) - plugin) <= 5.0 * error + 1e-3)


def test_a_transformation_score_enters_a_marginal_slope_model(
    gam_program: str, tmp_path: Path
) -> None:
    """The mean and the spread of a raw score depend on the ancestry ``pc1, pc2``. A model of the
    reference takes both out of the score of the study."""
    rng = np.random.default_rng(1)

    def people(n: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z, pc1, pc2 = rng.normal(size=(3, n))
        raw = 0.3 * pc1 - 0.2 * pc2 + np.exp(0.15 * pc1 + 0.1 * pc2 - 0.5) * z
        return z, {"pc1": pc1, "pc2": pc2, "raw": raw}

    _, reference = people(200)
    z, study = people(200)
    surface = "duchon(pc1, pc2, centers=10)"
    transform, scored = tmp_path / "transform.gam", tmp_path / "score.csv"
    gam(
        gam_program, "fit", write(tmp_path / "reference.csv", **reference), f"raw ~ {surface}",
        "--family", "transformation-normal", "--scale-dimensions", "--out", transform,
    )
    raw = write(tmp_path / "raw.csv", **study)
    gam(gam_program, "transformation-score", transform, raw, "--out", scored)
    score = read(scored, "score")
    assert abs(score.mean()) < 0.3 and 0.7 < score.std() < 1.3
    assert np.corrcoef(score, z)[0, 1] > max(0.95, np.corrcoef(study["raw"], z)[0, 1])

    # A prediction is the mean of the raw score for an ancestry. It once was the score of the raw
    # value in the table, which had to be there (#1612).
    ancestry = {name: study[name] for name in ("pc1", "pc2")}
    means = []
    for columns in (ancestry, study, {**study, "raw": study["raw"] + 1.0}):
        raw = write(tmp_path / "raw.csv", **columns)
        gam(gam_program, "predict", transform, raw, "--out", tmp_path / "mean.csv")
        means.append(read(tmp_path / "mean.csv", "mean"))
    np.testing.assert_allclose(means[1:], [means[0], means[0]], rtol=0.0, atol=1e-9)
    truth = 0.3 * study["pc1"] - 0.2 * study["pc2"]
    assert np.corrcoef(means[0], truth)[0, 1] > 0.7 and np.abs(means[0] - truth).mean() < 0.3
    gam(gam_program, "transformation-score", transform, raw, "--out", scored)
    assert np.all(read(scored, "score") > score)

    table = write(tmp_path / "study.csv", **study, **lives(rng, score, 0.4 * score))
    wiggle = " + linkwiggle(internal_knots=4)"
    survival = "Surv(entry, exit, event) ~ " + surface + " + timewiggle(internal_knots=4)"
    for formula, options in [
        (f"disease ~ {surface}", []),
        (survival, ["--survival-likelihood", "marginal-slope",
                    "--baseline-target", "gompertz-makeham"]),
    ]:
        model = tmp_path / "model.gam"
        options = ["--z-column", "z", "--slope-formula", surface + wiggle, *options]
        gam(
            gam_program, "fit", table, formula + wiggle, *options, "--scale-dimensions",
            "--out", model,
        )
        gam(gam_program, "predict", model, table, "--out", tmp_path / "out.csv")
