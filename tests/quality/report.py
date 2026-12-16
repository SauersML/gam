"""Summarize a quality run as Markdown, and fail unless it finished clean.

    python tests/quality/report.py quality.json [earlier.json]

A known loss stays a failure. With an earlier run at hand, the report says which
cases started to fail since then, which stopped, and which numbers got worse. The
last list also covers cases that failed before, where a new fault would not show.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from scipy.stats import binomtest


def worsened(run: dict[str, Any], earlier: dict[str, Any]) -> list[str]:
    """Scores and lower bars that got worse by more than 5 %, upper bars by more than a fifth of their limit.

    The data are drawn from fixed seeds, so the other tool's scores are the same
    in both runs and a changed log ratio is a change in gam.
    """

    def numbers(one: dict[str, Any]) -> dict[tuple[str, str, str, float], float]:
        found = {}
        for case in one["cases"]:
            for r in case["records"]:
                key = (case["case"].split("::", 1)[-1], r["metric"], r.get("tool", ""), 0.2 if r.get("most") else 0.05)
                if r["kind"] == "versus":
                    found[key] = r["log_ratio"]
                elif r["most"]:
                    found[key] = r["gam"] / r["most"]
                elif r["least"]:
                    found[key] = -r["gam"] / r["least"]
        return found

    now, then = numbers(run), numbers(earlier)
    changes = sorted(((now[key] - then[key], key) for key in now.keys() & then.keys()), reverse=True)
    return [f"{case} {metric}{f' against {tool}' if tool else ''} ({change:+.2f})" for change, (case, metric, tool, slack) in changes if change > slack]


def report(run: dict[str, Any], earlier: dict[str, Any] | None = None) -> tuple[list[str], bool]:
    cases = run["cases"]
    failed = [case for case in cases if case["outcome"] != "passed"]
    clean = bool(run["complete"]) and bool(cases) and not failed
    lines = [f"## Quality suite: {'clean' if clean else 'FAILED'}", ""]
    if earlier is not None:
        now, then = ({case["case"]: case["outcome"] == "passed" for case in one["cases"]} for one in (run, earlier))
        for what, names in (
            ("Started to fail", [name for name, ok in now.items() if not ok and then.get(name, True)]),
            ("Stopped failing", [name for name, ok in now.items() if ok and not then.get(name, True)]),
        ):
            lines.append(f"{what} since the engine of {earlier['engine'] or 'an unknown commit'}: {', '.join(names) or 'none'}.\n")
        lines.append(f"Got worse, also among the failing: {', '.join(worsened(run, earlier)) or 'none'}.\n")
    lines.append(f"{len(cases)} cases, {len(failed)} failed, {run['seconds']:.0f} s. Engine built from {run['engine'] or 'an unknown commit'}.")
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
    before = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    earlier = json.loads(before.read_text(encoding="utf-8")) if before is not None and before.exists() else None
    text, clean = report(json.loads(path.read_text(encoding="utf-8")), earlier)
    print("\n".join(text))
    sys.exit(0 if clean else 1)
