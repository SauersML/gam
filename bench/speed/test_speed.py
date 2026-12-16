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
        assert r["error"] < 0.6, r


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
