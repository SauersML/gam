"""Time gam, mgcv and pyGAM on everyday models. See README.md.

    python bench/speed/run.py                               1,000 to 100,000 rows
    python bench/speed/run.py --rows 1000000 --repeats 1    a million rows
    python bench/speed/run.py --only logistic --tools gam,mgcv_bam
    python bench/speed/run.py --hard                        the hard models, each with its own rows
    python bench/speed/run.py --slow                        the fits that open issues call slow, gam alone
    python bench/speed/run.py --report FILE...              print the report of earlier runs

Each measurement is a fresh process that loads the data, fits once and predicts once. The
time is wall time of the fit call and of the predict call; the memory is the peak of the
whole process. Every tool gets the same rows and the same number of threads.
"""

import argparse
import importlib.util
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from models import EVERYDAY, HARD, MODELS, SLOW

HERE = Path(__file__).resolve().parent
TOOLS = {
    "gam": "gamfit, defaults (smoothing chosen by REML/LAML)",
    "mgcv_gam": 'mgcv `gam(method = "REML")`',
    "mgcv_bam": 'mgcv `bam(method = "fREML", discrete = TRUE)`, its mode for large data',
    "pygam_grid": "pyGAM `gridsearch()`, its way of choosing the smoothing",
    "pygam_fixed": "pyGAM `fit()`, which does not choose the smoothing (every penalty is 0.6)",
}
LAST_KNOWN = (
    "Log loss of a new observation, and the time of the fit. The old numbers (hard.tsv) are cross-validated on other draws "
    "of the same kind of data, so only clear differences mean something."
)
KNOWN = (("gam", "log_loss"), ("mgcv_gam", "log_loss"), ("gam", "fit_s"))
THREADS = ("RAYON", "MATMUL", "OMP", "OPENBLAS", "MKL", "VECLIB", "NUMEXPR", "BLIS")


def available(tool: str) -> bool:
    if tool.startswith("mgcv"):
        return shutil.which("Rscript") is not None
    return importlib.util.find_spec("gamfit" if tool == "gam" else "pygam") is not None


def measure(tool: str, name: str, folder: Path, threads: int, limit: float) -> dict:
    model = MODELS[name]
    if tool.startswith("mgcv"):
        cmd = ["Rscript", str(HERE / "fit_mgcv.R"), tool, model.family, model.mgcv]
        cmd += [",".join(model.columns), str(threads), str(folder)]
    else:
        cmd = [sys.executable, str(HERE / "fit_python.py"), tool, name, str(folder)]
    env = os.environ | {f"{pool}_NUM_THREADS": str(threads) for pool in THREADS}
    env["VECLIB_MAXIMUM_THREADS"] = str(threads)
    for stale in ("out.json", "pred.bin"):
        (folder / stale).unlink(missing_ok=True)
    with open(folder / "log", "w") as log:
        # A scratch directory as cwd: python must import the installed gamfit, not ./gamfit.
        process = subprocess.Popen(cmd, cwd=folder, env=env, stdout=log, stderr=log)
        start, killed = time.monotonic(), False
        while True:
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                break
            if not killed and time.monotonic() - start > limit:
                process.kill()
                killed = True
            time.sleep(0.01)
        process.returncode = os.waitstatus_to_exitcode(status)
    peak = usage.ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
    result = {"peak_mb": peak, "cpu_s": usage.ru_utime + usage.ru_stime}
    if killed:
        return result | {"failed": f"over {limit:g} s"}
    if process.returncode or not (folder / "out.json").exists():
        text = (folder / "log").read_text(errors="replace").strip()
        short = " / ".join(text.splitlines()[-3:])[-400:]
        return result | {"failed": f"exit {process.returncode}: {short}", "log": text[-6000:]}
    scored = subprocess.run(
        [sys.executable, str(HERE / "simulate.py"), "score", str(folder)], capture_output=True, text=True, check=True
    )
    return result | json.loads((folder / "out.json").read_text()) | json.loads(scored.stdout)


def machine() -> str:
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((line.split(": ")[1] for line in lines if line.startswith("model name")), cpu)
    return f"{cpu}, {platform.system()}"


def run(args: argparse.Namespace) -> list[dict]:
    tools = [tool for tool in args.tools if available(tool) or print(f"{tool}: not installed, left out")]
    names = [name for name in (HARD if args.hard else SLOW if args.slow else EVERYDAY) if any(part.lower() in name.lower() for part in args.only)]
    records, too_slow = [], {}
    host = {"machine": machine(), "threads": args.threads, "date": time.strftime("%Y-%m-%d")}
    with tempfile.TemporaryDirectory() as folder, open(args.out, "a") as out:
        for rows, name in dict.fromkeys((MODELS[name].rows or rows, name) for rows in sorted(args.rows) for name in names):
            for seed in range(args.repeats):
                todo = [tool for tool in tools if MODELS[name].has(tool)]
                if any((tool, name) not in too_slow for tool in todo):
                    make = [sys.executable, str(HERE / "simulate.py"), "make", name, str(rows), str(seed), folder]
                    subprocess.run(make, check=True)
                for tool in todo:
                    # What is skipped is written down too: a slowdown must not look like a shorter table.
                    got = {"failed": too_slow[tool, name]} if (tool, name) in too_slow else None
                    got = got or measure(tool, name, Path(folder), args.threads, args.limit)
                    if got.get("failed", "").startswith("over"):  # a larger n would not finish either
                        too_slow[tool, name] = f"not run, {got['failed']} at {rows:,} rows"
                    record = {"tool": tool, "model": name, "rows": rows, "seed": seed} | got | host
                    records.append(record)
                    print(json.dumps(record), file=out, flush=True)
                    shown = got.get("failed") or (
                        f"fit {got['fit_s']:.3g} s, predict {got['predict_s']:.3g} s, "
                        f"{got['peak_mb']:.0f} MB, error {got['error']:.3f}"
                    )
                    print(f"{rows:>9,}  {name:28} {tool:12} {shown}", flush=True)
    return records


def report(records: list[dict]) -> str:
    """Markdown: where gam is behind first, then one table per measure."""
    tools = [tool for tool in TOOLS if any(r["tool"] == tool for r in records)]
    cells: dict[tuple, list[dict]] = {}
    for r in records:
        cells.setdefault((r["model"], r["rows"], r["tool"]), []).append(r)
    keys = sorted({key[:2] for key in cells}, key=lambda key: (list(MODELS).index(key[0]), key[1]))

    def median(model: str, rows: int, tool: str, measure: str) -> float | None:
        got = [r[measure] for r in cells.get((model, rows, tool), []) if measure in r and "failed" not in r]
        return statistics.median(got) if got else None

    def table(measure: str, digits: str) -> list[str]:
        lines = ["| model | rows | " + " | ".join(f"`{t}`" for t in tools) + " |", "|---|--:" + "|--:" * len(tools) + "|"]
        for model, rows in keys:
            values = {tool: median(model, rows, tool, measure) for tool in tools}
            best = min((v for v in values.values() if v is not None), default=None)
            row = []
            for tool, value in values.items():
                tried = cells.get((model, rows, tool), [])
                failed = [r["failed"] for r in tried if "failed" in r]
                if value is not None:
                    text = format(value, digits)
                    text = f"**{text}**" if value == best else text
                    fits = [r for r in tried if "failed" not in r]
                    if measure == "error" and len(fits) > 1:  # a median hides a fault that only some data sets have
                        text += f" ({max(r['error'] for r in fits):{digits}})"
                    row.append(text + (f", {len(failed)} of {len(tried)} failed" if failed else ""))
                else:
                    row.append("" if not failed else "failed" if failed[0].startswith("exit") else failed[0])
            lines.append(f"| {model} | {rows:,} | " + " | ".join(row) + " |")
        return lines

    behind = []
    for model, rows in keys:
        mine = median(model, rows, "gam", "fit_s")
        others = [(median(model, rows, t, "fit_s"), t) for t in tools if t not in ("gam", "pygam_fixed")]
        others = [(v, t) for v, t in others if v is not None]
        if others and (mine is None or mine > min(others)[0]):
            best, tool = min(others)
            behind.append((mine / best if mine else float("inf"), model, rows, mine, best, tool))
    behind.sort(key=lambda b: -b[0])
    contested = [k for k in keys if any(median(*k, t, "fit_s") for t in tools if t not in ("gam", "pygam_fixed"))]

    versions = {r["tool"].split("_")[0]: r["version"] for r in records if "version" in r}
    hosts = {(r["machine"], r["threads"], r["date"]) for r in records}
    lines = [f"- `{tool}`: {TOOLS[tool]}, version {versions.get(tool.split('_')[0], 'unknown')}" for tool in tools]
    lines += [f"- Measured on {m}, {t} threads, {d}." for m, t, d in sorted(hosts)]
    lines += ["", "## Where gam is slower", ""]
    lines += [
        f"gam fits slower than the fastest other tool that chooses the smoothing in {len(behind)} of "
        f"{len(contested)} cases.",
        "",
    ]
    if behind:
        lines += ["| model | rows | gam, s | fastest other, s | tool | times slower |", "|---|--:|--:|--:|---|--:|"]
        for ratio, model, rows, mine, best, tool in behind:
            mine_text = "no fit" if mine is None else f"{mine:.3g}"
            ratio_text = "" if mine is None else f"{ratio:.1f}"
            lines.append(f"| {model} | {rows:,} | {mine_text} | {best:.3g} | `{tool}` | {ratio_text} |")
    for title, measure, digits in (
        ("Fit time, seconds", "fit_s", ".3g"),
        ("Prediction time for as many new rows, seconds", "predict_s", ".3g"),
        ("Peak memory of the process, MB", "peak_mb", ".0f"),
        ("Error: RMSE to the true mean, as a share of its standard deviation (worst data set)", "error", ".3f"),
    ):
        lines += ["", f"## {title}", "", *table(measure, digits)]
    known = [(model, rows) for model, rows in keys if MODELS[model].last]
    if known:
        lines += ["", "## Against the last known result", "", LAST_KNOWN, ""]
        lines += ["| model | gam | mgcv | gam then | mgcv then | gam, s | gam then, s | |", "|---|--:|--:|--:|--:|--:|--:|---|"]
    for model, rows in known:
        last, tried = MODELS[model].last, cells.get((model, rows, "gam"), [])
        failed = sum("failed" in r for r in tried)
        notes = [f"gam failed {failed} of {len(tried)}"] * bool(failed)
        notes += [f"mgcv uses {last['mgcv_k']} functions"] * last["mgcv_k"].isdigit() + [last["note"]] * bool(last["note"])
        now = [median(model, rows, tool, measure) for tool, measure in KNOWN]
        shown = ["" if value is None else format(value, ".4f") for value in now[:2]]
        seconds = "" if now[2] is None else format(now[2], ".3g")
        row = [model, *shown, last["gam_loss"], last["mgcv_loss"], seconds, last["gam_s"], "; ".join(notes)]
        lines.append("| " + " | ".join(row) + " |")
    failures = [r for r in records if "failed" in r]
    if failures:
        lines += ["", "## Fits that did not finish", ""]
        lines += [f"- `{r['tool']}`, {r['model']}, {r['rows']:,} rows, seed {r['seed']}: {r['failed']}" for r in failures]
    return "\n".join(lines) + "\n"


def main() -> None:
    comma = lambda kind: lambda text: [kind(part) for part in text.split(",")]  # noqa: E731
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=comma(int), default=[1_000, 10_000, 100_000])
    p.add_argument("--only", type=comma(str), default=[""], help="models whose name contains one of these")
    p.add_argument("--hard", action="store_true", help="the hard models instead of the everyday ones")
    p.add_argument("--slow", action="store_true", help="the fits that open issues call slow")
    p.add_argument("--tools", type=comma(str), default=list(TOOLS), help=", ".join(TOOLS))
    p.add_argument("--repeats", type=int, default=3, help="data sets per case; the report shows medians")
    mine = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    p.add_argument("--threads", type=int, default=mine, help="default: the cores this process may use")
    p.add_argument("--limit", type=float, default=300, help="seconds before a process is stopped")
    p.add_argument("--out", type=Path, default=Path("speed.jsonl"), help="measurements are appended here")
    p.add_argument("--report", type=Path, nargs="+", metavar="FILE")
    args = p.parse_args()
    if args.report:
        records = [json.loads(line) for path in args.report for line in path.read_text().splitlines()]
    else:
        records = run(args)
    print("\n" + report(records) if not args.report else report(records), end="")


if __name__ == "__main__":
    main()
