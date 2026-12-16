"""Summarize a quality run as Markdown.

    python tests/quality/report.py quality.json [earlier.json]

A lost comparison is a failure in every report until it is won. The exit code
says what the run adds to that list:

    0  every case was measured, and none fails that passed in the earlier run
    3  every case was measured, and one started to fail
    2  something was not measured: the run was cut short, or a case failed for
       another reason than gam, such as a missing package. The next run must not
       be compared with this one.

With an earlier run at hand, the report opens with the cases that started to fail,
those that stopped, and the numbers that got worse. The last list also covers cases
that failed before, where a new fault would not show.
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


def report(run: dict[str, Any], earlier: dict[str, Any] | None = None) -> tuple[list[str], int]:
    cases = run["cases"]
    failed = [case for case in cases if case["outcome"] != "passed"]
    unmeasured = run["unfinished"] + [case["case"] for case in failed if not case["gam_failed"]]
    measured = bool(run["complete"]) and bool(cases) and not unmeasured
    code = 0 if measured else 2
    verdict = "NOT MEASURED IN FULL" if not measured else f"{len(failed)} cases fail" if failed else "every case passes"
    lines = [f"## Quality suite: {verdict}", ""]
    if not measured:
        lines.append(f"**Not measured:** {', '.join(unmeasured) or 'unknown'}.\n")
    if earlier is not None:
        now, then = ({case["case"]: case["outcome"] == "passed" for case in one["cases"]} for one in (run, earlier))
        started = [name for name, ok in now.items() if not ok and then.get(name, True)]
        if measured and started:
            code = 3
        for what, names in (
            ("Started to fail", started),
            ("Stopped failing", [name for name, ok in now.items() if ok and not then.get(name, True)]),
        ):
            lines.append(f"{what} since the engine of {earlier['engine'] or 'an unknown commit'}: {', '.join(names) or 'none'}.\n")
        lines.append(f"Got worse, also among the failing: {', '.join(worsened(run, earlier)) or 'none'}.\n")
    lines.append(f"{len(cases)} cases, {len(failed)} failed, {run['seconds']:.0f} s. Engine built from {run['engine'] or 'an unknown commit'}.")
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
    return lines, code


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"{path} does not exist: the suite never started")
        sys.exit(2)
    before = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    earlier = json.loads(before.read_text(encoding="utf-8")) if before is not None and before.exists() else None
    text, code = report(json.loads(path.read_text(encoding="utf-8")), earlier)
    print("\n".join(text))
    sys.exit(code)
