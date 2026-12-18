"""Where a fit spends its time: the share of each engine function, callers included, and how often each step runs.

    RUSTFLAGS="-C force-frame-pointers=yes" maturin develop --profile release-dev
    python bench/speed/where.py --only sphere,probit --limit 120

Needs Linux and `perf`. The fit runs on one thread, so every sample has its whole chain of callers; on several
threads the work of a pool has lost them. A fit over the limit is cut off, and its table covers the time until then.
A second run with logging on counts the evaluations of the criterion and the inner solves. Its seconds mean
nothing: the log asks for quantities that a fit does not need.
"""

import argparse
import collections
import os
import re
import subprocess
import sys
import tempfile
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


def functions(line: str) -> str:
    """`gam_solve::reml::objective::evaluate`, without offsets, hashes and generic arguments."""
    name = re.sub(r"^\s*[0-9a-f]+ ", "", line.rstrip())
    name = re.sub(r"\+0x[0-9a-f]+$|::h[0-9a-f]{16}\b", "", re.sub(r" \([^()]*\)$", "", name))
    name = re.sub(r"^<(.+?) as .+?>::", r"\1::", name)
    while (shorter := re.sub(r"<[^<>]*>", "", name)) != name and shorter.strip(":"):
        name = shorter
    return name


def profile(command: list[str], env: dict, folder: Path, limit: float) -> None:
    data = folder / "perf.data"
    record = ["perf", "record", "-q", "-F", str(RATE), "--call-graph", "fp", "-o", str(data), "--", *command]
    done = subprocess.run(["timeout", "-s", "INT", str(limit), *record], env=env, cwd=folder, capture_output=True, text=True)
    print("   cut off" if done.returncode == 124 else f"   ended with {done.returncode}: {done.stderr[-300:].strip()}")
    script = subprocess.Popen(["perf", "script", "-i", str(data), "-F", "ip,sym"], stdout=subprocess.PIPE, text=True)
    inside, own, stack, samples = collections.Counter(), collections.Counter(), [], 0
    for line in script.stdout:
        if line.strip():
            stack.append(functions(line))
        elif stack:
            samples += 1
            own[stack[0]] += 1
            inside.update({name for name in stack if name.startswith(("gam", "<gam"))})
            stack = []
    print(f"   {samples / RATE:.1f} s on the processor")
    for title, counts, least in (("with everything it calls", inside, 0.03), ("by itself", own, 0.015)):
        print(f"   -- {title}")
        for name, count in counts.most_common(60):
            if count >= least * samples:
                print(f"   {count / RATE:8.2f} s {100 * count / samples:5.1f} %  {name[:150]}")


def count(command: list[str], env: dict, folder: Path, limit: float) -> None:
    logged = ["timeout", str(limit), sys.executable, "-c", LOGGED, str(HERE), *command[1:]]
    log = subprocess.Popen(logged, env=env, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    steps, inner = collections.Counter(), collections.Counter()
    for line in log.stdout:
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
            print(f"   {line.strip()[:200]}")
    print(f"   {'cut off, until then ' if log.wait() == 124 else ''}{dict(steps)}; inner {dict(+inner)}")


def main() -> None:
    comma = lambda text: text.split(",")  # noqa: E731
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", type=comma, required=True, help="models whose name contains one of these")
    p.add_argument("--rows", type=int, default=10_000, help="for models without rows of their own")
    p.add_argument("--limit", type=float, default=120, help="seconds before a fit is cut off")
    args = p.parse_args()
    env = os.environ | {f"{pool}_NUM_THREADS": "1" for pool in THREADS}
    for name, model in MODELS.items():
        if not any(part.lower() in name.lower() for part in args.only):
            continue
        rows = model.rows or args.rows
        print(f"== {name}, {rows:,} rows: {model.gam}", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, HERE / "simulate.py", "make", name, str(rows), "0", folder], check=True)
            command = [sys.executable, str(HERE / "fit_python.py"), "gam", name, folder]
            profile(command, env, Path(folder), args.limit)
            count(command, env, Path(folder), args.limit)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
