"""Where a fit spends its time: the share of each engine function, callers included, and how often each step runs.

    RUSTFLAGS="-C force-frame-pointers=yes" maturin develop --profile release-dev
    python bench/speed/where.py --only sphere,probit --limit 120 --logs logs

Needs Linux and `perf`. On one thread every sample has its whole chain of callers; the workers of a pool have lost
them, but with `--threads 4` a third table shows what runs while no other thread works. A fit over the limit is cut
off, and its table covers the time until then.
A second run with logging on counts the evaluations of the criterion and the inner solves. Its seconds are too long:
the log asks for quantities that a fit does not need. `--logs` keeps every line of it with its second.
"""

import argparse
import collections
import functools
import gzip
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from models import MODELS
from run import THREADS

HERE = Path(__file__).resolve().parent
RATE = 97  # samples a second, prime so that it does not beat with periodic work
LOGGED = """
import logging, runpy, sys
logging.basicConfig(level=5, format="%(message)s", stream=sys.stdout)
sys.path.insert(0, sys.argv[1])
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@functools.cache
def function(symbol: str) -> str:
    """`gam_solve::reml::objective::evaluate`, without offsets, hashes and generic arguments."""
    name = re.sub(r"\+0x[0-9a-f]+$|::h[0-9a-f]{16}\b", "", re.sub(r" \([^()]*\)$", "", symbol))
    name = re.sub(r"^<(.+?) as .+?>::", r"\1::", name)
    while (shorter := re.sub(r"<[^<>]*>", "", name)) != name and shorter.strip(":"):
        name = shorter
    return name


def profile(command: list[str], env: dict, folder: Path, limit: float, threads: int) -> None:
    data = folder / "perf.data"
    record = ["perf", "record", "-q", "-F", str(RATE), "--call-graph", "fp", "-o", str(data), "--", *command]
    begin = time.monotonic()
    done = subprocess.run(["timeout", "-s", "INT", str(limit), *record], env=env, cwd=folder, capture_output=True, text=True)
    end = "cut off" if done.returncode == 124 else f"ended with {done.returncode}: {done.stderr[-300:].strip()}"
    print(f"   {end} after {time.monotonic() - begin:.1f} s with loading, {threads} threads")
    fields = ["perf", "script", "-i", str(data), "-F", "tid,time,ip,sym"]
    script = subprocess.Popen(fields, stdout=subprocess.PIPE, text=True)
    samples = []  # the tenth of a second, the thread, its functions from the innermost out
    for line in script.stdout:
        if found := re.match(r"\s*(\d+)\s+(\d+\.\d+):", line):
            samples.append((int(10 * float(found[2])), found[1], []))
        elif samples and len(parts := line.split(None, 1)) == 2:
            samples[-1][2].append(function(parts[1].rstrip()))
    samples = [sample for sample in samples if sample[2]]
    busy = collections.defaultdict(collections.Counter)
    for tenth, thread, _ in samples:
        busy[tenth][thread] += 1
    single = {tenth for tenth, threads_ in busy.items() if max(threads_.values()) >= 0.9 * threads_.total()}
    inside, own, alone = collections.Counter(), collections.Counter(), collections.Counter()
    for tenth, _, stack in samples:
        called = {name for name in stack if name.startswith("gam")}
        own[stack[0]] += 1
        inside.update(called)
        if tenth in single:
            alone.update(called)
    print(f"   {len(samples) / RATE:.1f} s on the processor, one thread alone in {len(single) / 10:.1f} of {len(busy) / 10:.1f} s")
    tables = [("with everything it calls", inside, 0.03), ("by itself", own, 0.015)]
    if threads > 1:
        tables.append(("with everything it calls, while no other thread works", alone, 0.03))
    for title, counts, least in tables:
        print(f"   -- {title}")
        for name, count in counts.most_common(60):
            if count >= least * len(samples):
                print(f"   {count / RATE:8.2f} s {100 * count / len(samples):5.1f} %  {name[:150]}")


def count(command: list[str], env: dict, folder: Path, limit: float, keep: Path | None) -> None:
    logged = ["timeout", str(limit), sys.executable, "-c", LOGGED, str(HERE), *command[1:]]
    log = subprocess.Popen(logged, env=env, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    steps, inner, begin = collections.Counter(), collections.Counter(), time.monotonic()
    kept = gzip.open(keep, "wt") if keep else open(os.devnull, "w")
    for line in log.stdout:
        second = f"{time.monotonic() - begin:8.2f}"
        kept.write(f"{second} {line}")
        if found := re.search(r"outer eval end(?: order=(\w+))?", line):
            steps[f"outer {found[1] or 'operator'}"] += 1
        elif "cache hit" in line:
            steps["answered from the cache"] += 1
        elif found := re.search(r"inner pirls solve iters=(\d+)", line):
            inner["solves"] += 1
            inner["steps"] += int(found[1])
        elif found := re.search(r"\[eigh\] dim=(\d+)", line):
            inner[f"eigendecompositions of {found[1]}"] += int(found[1]) > 100
        elif re.search(r"\[GAM fit\]|\[growth\].*->|searching in canonical|entering the outer search", line):
            print(f"   {second} s {line.strip()[:200]}")
    kept.close()
    print(f"   {'cut off, until then ' if log.wait() == 124 else ''}{dict(steps)}; inner {dict(+inner)}")


def main() -> None:
    comma = lambda text: text.split(",")  # noqa: E731
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", type=comma, required=True, help="models whose name contains one of these")
    p.add_argument("--rows", type=int, default=10_000, help="for models without rows of their own")
    p.add_argument("--limit", type=float, default=120, help="seconds before a fit is cut off")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--logs", type=Path, help="a folder for the whole log of every fit")
    args = p.parse_args()
    env = os.environ | {f"{pool}_NUM_THREADS": str(args.threads) for pool in THREADS}
    if args.logs:
        args.logs.mkdir(parents=True, exist_ok=True)
    for name, model in MODELS.items():
        if not any(part.lower() in name.lower() for part in args.only):
            continue
        rows = model.rows or args.rows
        print(f"== {name}, {rows:,} rows: {model.gam}", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, HERE / "simulate.py", "make", name, str(rows), "0", folder], check=True)
            command = [sys.executable, str(HERE / "fit_python.py"), "gam", name, folder]
            profile(command, env, Path(folder), args.limit, args.threads)
            title = re.sub(r"\W+", "-", name).strip("-")
            count(command, env, Path(folder), args.limit, args.logs and args.logs / f"{title}-{args.threads}.log.gz")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
