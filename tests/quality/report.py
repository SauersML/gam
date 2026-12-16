"""Summarize a quality run as Markdown, and fail unless it finished clean.

    python tests/quality/report.py quality.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from scipy.stats import binomtest


def report(run: dict[str, Any]) -> tuple[list[str], bool]:
    cases = run["cases"]
    failed = [case for case in cases if case["outcome"] != "passed"]
    clean = bool(run["complete"]) and bool(cases) and not failed
    lines = [f"## Quality suite: {'clean' if clean else 'FAILED'}", ""]
    lines.append(f"{len(cases)} cases, {len(failed)} failed, {run['seconds']:.0f} s.")
    if not run["complete"]:
        lines.append(f"**The run did not finish.** Not measured: {', '.join(run['unfinished']) or 'unknown'}.")
    versus = [(case["case"].split("::", 1)[-1], r) for case in cases for r in case["records"] if r["kind"] == "versus"]
    wins = sum(r["log_ratio"] < 0 for _, r in versus)
    if versus:
        p = binomtest(wins, len(versus)).pvalue
        lines.append(f"gam is ahead in {wins} of {len(versus)} comparisons (sign test p = {p:.2g}).")
    lines += ["", "| case | tool | metric | gam | tool's | log ratio | se | splits won |", "|---|---|---|---|---|---|---|---|"]
    for name, r in sorted(versus, key=lambda item: -item[1]["log_ratio"]):
        gam, other = (sum(r[key]) / len(r[key]) for key in ("gam", "reference"))
        error = "" if r["sem"] is None else f"{r['sem']:.3f}"
        flag = "" if r["ok"] else " **fails**"
        lines.append(f"| {name}{flag} | {r['tool']} | {r['metric']} | {gam:.4g} | {other:.4g} | {r['log_ratio']:+.3f} | {error} | {r['gam_wins']}/{r['splits']} |")
    for case in failed:
        lines += ["", f"### {case['case']}: {case['outcome']}", "", "```", case["message"][-2000:], "```"]
    return lines, clean


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if not path.exists():
        sys.exit(f"{path} does not exist: the suite never started")
    text, clean = report(json.loads(path.read_text(encoding="utf-8")))
    print("\n".join(text))
    sys.exit(0 if clean else 1)
