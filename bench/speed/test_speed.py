"""The speed benchmark runs end to end, and its report hides neither a loss nor a failure."""

import json
import subprocess
import sys
from pathlib import Path

RUN = [sys.executable, str(Path(__file__).with_name("run.py"))]


def test_small_run_measures_every_tool(tmp_path: Path) -> None:
    out = tmp_path / "speed.jsonl"
    command = [*RUN, "--rows", "300", "--repeats", "1", "--only", "one smooth,logistic,smooth per group"]
    command += ["--tools", "gam,pygam_grid,pygam_fixed", "--out", str(out)]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(records) == 9
    for r in records:
        assert "failed" not in r, r
        assert r["fit_s"] > 0 and r["predict_s"] > 0 and r["peak_mb"] > 10, r
        # 1 is no better than a constant. A fixed penalty overfits 300 rows, so only gam is held to more.
        assert r["error"] < (0.6 if r["tool"] == "gam" else 1), r


def test_every_model_can_be_drawn(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import numpy as np
    from models import MODELS
    from simulate import make

    for name, model in MODELS.items():
        rows = min(model.rows or 40, 40)
        make(model, rows, 0, tmp_path)
        train = np.fromfile(tmp_path / "train.bin").reshape(len(model.columns) + 1, -1)
        test, truth = np.fromfile(tmp_path / "test.bin"), np.fromfile(tmp_path / "truth.bin")
        assert train.shape[1] == truth.size == rows and test.size == rows * len(model.columns), name
        assert np.isfinite(train).all() and np.isfinite(test).all() and truth.std() > 0, name
        assert model.family != "binomial" or set(train[-1]) == {0, 1}, name


def test_report_puts_losses_first_and_names_failures(tmp_path: Path) -> None:
    host = {"machine": "m", "threads": 4, "date": "2026-01-01", "rows": 1000, "seed": 0}
    fit = {"predict_s": 0.1, "peak_mb": 100.0, "error": 0.1, "version": "1"}
    records = [
        host | fit | {"tool": "gam", "model": "one smooth", "fit_s": 6.0},
        host | fit | {"tool": "mgcv_bam", "model": "one smooth", "fit_s": 2.0},
        host | fit | {"tool": "gam", "model": "4 smooths", "fit_s": 1.0},
        host | fit | {"tool": "mgcv_bam", "model": "4 smooths", "fit_s": 2.0},
        # pyGAM without a choice of smoothing is shown but is not a rival.
        host | fit | {"tool": "pygam_fixed", "model": "4 smooths", "fit_s": 0.1},
        host | {"tool": "gam", "model": "20 smooths", "failed": "over 300 s", "peak_mb": 900.0},
        host | fit | {"tool": "mgcv_bam", "model": "20 smooths", "fit_s": 5.0},
    ]
    path = tmp_path / "speed.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    done = subprocess.run([*RUN, "--report", str(path)], capture_output=True, text=True, check=True)
    losses = done.stdout.split("## Fit time")[0]
    assert "slower than the fastest other tool that chooses the smoothing in 2 of 3 cases" in losses
    rows = [line for line in losses.splitlines() if line.startswith("| ") and "1,000" in line]
    assert [row.split(" | ")[0] for row in rows] == ["| 20 smooths", "| one smooth"]
    assert "no fit" in rows[0] and rows[1].endswith("| 3.0 |")
    assert "- `gam`, 20 smooths, 1,000 rows, seed 0: over 300 s" in done.stdout


def test_what_a_time_limit_skips_is_written_down(tmp_path: Path, monkeypatch) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import run

    def measure(tool: str, name: str, folder: Path, threads: int, limit: float) -> dict:
        calls.append(tool)
        if tool == "gam" and calls.count("gam") == 2:
            return {"failed": f"over {limit:g} s", "peak_mb": 1.0}
        return {"fit_s": 0.5, "predict_s": 0.1, "peak_mb": 1.0, "error": 0.1, "version": "1"}

    calls: list[str] = []
    out = tmp_path / "speed.jsonl"
    monkeypatch.setattr(run, "measure", measure)
    monkeypatch.setattr(run, "available", lambda tool: True)
    command = ["run.py", "--rows", "40,50", "--repeats", "3", "--only", "one smooth", "--limit", "7"]
    monkeypatch.setattr(sys, "argv", [*command, "--tools", "gam,mgcv_gam", "--out", str(out)])
    run.main()
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(records) == 12 and calls.count("gam") == 2 and calls.count("mgcv_gam") == 6
    failed = [r.get("failed") for r in records if r["tool"] == "gam"]
    assert failed == [None, "over 7 s", *["not run, over 7 s at 40 rows"] * 4]
    text = run.report(records)
    assert "| one smooth | 40 | **0.5**, 2 of 3 failed | **0.5** |" in text
    assert "| one smooth | 50 | not run, over 7 s at 40 rows | **0.5** |" in text


def test_a_refused_hard_model_counts_as_a_failure_of_gam(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from models import HARD

    name, model = next((n, m) for n, m in HARD.items() if m.last["scenario"] == "geo_disease_eas_duchon_k4_downsample500x")
    host = {"machine": "m", "threads": 4, "date": "2026-01-01", "rows": model.rows, "model": name, "peak_mb": 90.0}
    fit = {"fit_s": 0.1, "predict_s": 0.1, "error": 0.5, "log_loss": 0.6, "version": "1"}
    records = [host | fit | {"tool": "mgcv_gam", "seed": 0}, host | {"tool": "gam", "seed": 0, "failed": "exit 1: refused"}]
    path = tmp_path / "speed.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    text = subprocess.run([*RUN, "--report", str(path)], capture_output=True, text=True, check=True).stdout
    assert "in 1 of 1 cases" in text and "gam failed 1 of 1" in text
    assert f"| {name} |  | 0.6000 | {model.last['gam_loss']} | {model.last['mgcv_loss']} |" in text


def test_the_report_shows_a_bad_fit_that_the_median_hides(tmp_path: Path) -> None:
    host = {"machine": "m", "threads": 4, "date": "2026-01-01", "tool": "gam", "model": "4 smooths", "rows": 100_000}
    fit = {"fit_s": 0.1, "predict_s": 0.1, "peak_mb": 90.0, "version": "1"}
    path = tmp_path / "speed.jsonl"
    path.write_text("".join(json.dumps(host | fit | {"seed": i, "error": e}) + "\n" for i, e in enumerate((0.02, 0.07, 0.021))))
    text = subprocess.run([*RUN, "--report", str(path)], capture_output=True, text=True, check=True).stdout
    assert "| 4 smooths | 100,000 | **0.021** (0.070) |" in text


def test_the_truth_of_a_small_sample_has_the_sample_share_of_events(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import numpy as np
    from models import HARD
    from simulate import make

    model = next(m for m in HARD.values() if m.rows == 9)
    risk = []
    for seed in range(100):
        make(model, model.rows, seed, tmp_path)
        risk.append(np.fromfile(tmp_path / "truth.bin").mean())
    assert abs(np.mean(risk) - 4 / 9) < 0.03, np.mean(risk)
