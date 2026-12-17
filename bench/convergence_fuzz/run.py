"""Convergence-fuzz driver: run a plan of seeded fits, write records and a report.

    cd bench && python -m convergence_fuzz.run PLAN --out DIR [--jobs J]

Plans:

``additive``
    ``additive.py`` cases ``0..ADDITIVE_CASES-1`` x every ``n`` of ``N_GRID`` below
    ``LARGE_N`` x every family, plus cases ``0..LARGE_N_CASES-1`` at ``LARGE_N``:
    1692 reps, 3384 fits (each rep fits the model and its permuted/rescaled twin).
``terms``
    ``terms.py``: 120 term structures x n in {50, 500, 5000} x three families, 1080 fits.
``families``
    ``families.py``: every family and link x every data regime x n in {50, 500, 5000} x
    three seeds.
``quick``
    the regression test (``test_quick.py`` requires zero failures): the seeded fixture of
    every root cause this fuzzer found and fixed, fixed ``terms`` cases that cover every
    term kind, and every family label at four regimes. Causes still open are tracked by
    the reports of the full plans, not by ``quick``.

Every rep is one ``worker.py`` subprocess launched through ``isolated.run_isolated``:
pinned single-thread pools, process-tree RSS polling, and a scratch working directory.
``--jobs`` runs that many reps side by side. The per-rep timeout and memory cap are the
harness's safety net, not a solver budget: a rep that trips either is recorded as a
``hang`` / ``memcap`` failure (see ``triage.py``), never retried or excused.

Writes ``DIR/records.jsonl`` (one object per rep, in plan order),
``DIR/meta.json`` and ``DIR/report.md`` (failure counts by cause).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil

from . import additive, families, triage

BENCH_DIR = Path(__file__).resolve().parent.parent
try:  # imported as bench.convergence_fuzz
    from .. import isolated
except ImportError:  # imported as a top-level package (pytest's importlib mode)
    sys.path.insert(0, str(BENCH_DIR))
    import isolated  # type: ignore[no-redef]

N_GRID: tuple[int, ...] = (30, 100, 1_000, 10_000)
ADDITIVE_CASES = 180
# A rep at n = 10 000 costs one to fifteen single-threaded minutes, a hundred
# times one at n = 1 000, so the largest n is drawn on fewer cases. It still
# spans every covariate count (cases 0..23 draw p = 1..8).
LARGE_N = 10_000
LARGE_N_CASES = 24
# Safety net only (see module docstring). The slowest certified reps of the
# additive plan (binomial, n = 10 000, both fits) take about five minutes
# single-threaded under full-host load.
TIMEOUT_S = 900.0

FUZZ_NS: tuple[int, ...] = (50, 500, 5_000)
TERM_CASES = 120
FAMILY_SEEDS = 3
# The quick mode. The term cases together cover every term kind.
QUICK_NS: tuple[int, ...] = (50, 500)
QUICK_TERM_CASES: tuple[int, ...] = (5, 7, 31, 100, 101)
QUICK_REGIMES: tuple[str, ...] = ("base", "edge", "zeros", "lowdisp")


@dataclass(frozen=True)
class Rep:
    kind: str
    case: int | str
    family: str
    n: int
    seed: int = 0

    @property
    def args(self) -> list[str]:
        """The worker's arguments, which rerun this rep in isolation."""
        return [self.kind, str(self.case), self.family, str(self.n), str(self.seed)]


# One seeded rep per root cause this fuzzer found and fixed in the engine: the
# smallest failing (case, family, n) of that cause's cluster in the "before"
# run. Kept in ``quick`` forever, so the cause cannot come back unnoticed.
FIXTURES: dict[str, Rep] = {
    # The latched #784 block was re-ranked by |gamma| at every rho, so the
    # spliced criterion jumped where two directions' |gamma| crossed.
    "block-correction-reselected": Rep("additive", 0, "binomial", 1000),
    # The dispersion profile evaluated the shape and phi at exp(eta) whatever the
    # link, so on the inverse link the fitted scale was far off the truth.
    "gamma-inverse-scale": Rep("families", "base", "gamma(inverse)", 500),
    # The binomial normalizer required w * y to be an exact integer, which most
    # stored proportions k / w miss by an ulp.
    "binomial-trials-ulp-logit": Rep("families", "lowdisp", "binomial-trials(logit)", 50),
    "binomial-trials-ulp-cloglog": Rep("families", "lowdisp", "binomial-trials(cloglog)", 500),
}


def _additive() -> list[Rep]:
    return [
        Rep("additive", case, family, n)
        for case in range(ADDITIVE_CASES)
        for n in N_GRID
        if n < LARGE_N or case < LARGE_N_CASES
        for family in additive.FAMILIES
    ]


def _terms(cases: Iterable[int], ns: tuple[int, ...]) -> list[Rep]:
    return [Rep("terms", c, f, n) for n in ns for f in additive.FAMILIES for c in cases]


def _families(regimes: tuple[str, ...], ns: tuple[int, ...], seeds: int) -> list[Rep]:
    return [
        Rep("families", regime, label, n, seed)
        for n in ns
        for label in families.FAMILY_LABELS
        for regime in regimes
        for seed in range(seeds)
    ]


def _quick() -> list[Rep]:
    reps = list(FIXTURES.values())
    reps += _terms(QUICK_TERM_CASES, QUICK_NS)
    reps += _families(QUICK_REGIMES, QUICK_NS, 1)
    return list(dict.fromkeys(reps))


PLANS: dict[str, Callable[[], list[Rep]]] = {
    "additive": _additive,
    "terms": lambda: _terms(range(TERM_CASES), FUZZ_NS),
    "families": lambda: _families(families.REGIMES, FUZZ_NS, FAMILY_SEEDS),
    "quick": _quick,
}


def run_one(rep: Rep, cwd: str, timeout_s: float, memcap_mb: float) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "convergence_fuzz.worker",
        *rep.args,
    ]
    rec = isolated.run_isolated(
        cmd, cwd, timeout_s, memcap_mb, env_extra={"PYTHONPATH": str(BENCH_DIR)}
    )
    rec.update(asdict(rep))
    rec["causes"] = triage.failure_causes(rec)
    return rec


def run_plan(
    reps: list[Rep],
    out_dir: Path,
    jobs: int,
    timeout_s: float,
    memcap_mb: float,
    plan_name: str,
    progress: bool = True,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "plan": plan_name,
        "reps": len(reps),
        "jobs": jobs,
        "timeout_s": timeout_s,
        "memcap_mb": memcap_mb,
        "safety_net": "timeout_s and memcap_mb are a harness safety net, not a solver budget",
        "thread_env": isolated.THREAD_ENV,
        "root_seed": additive.ROOT_SEED,
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "nproc": isolated.cores(),
        "git_sha": isolated.git_sha(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    records: list[dict[str, Any]] = []
    with (
        tempfile.TemporaryDirectory(prefix="convergence_fuzz_") as cwd,
        (out_dir / "records.jsonl").open("w") as fh,
        ThreadPoolExecutor(max_workers=jobs) as pool,
    ):
        futures = [pool.submit(run_one, rep, cwd, timeout_s, memcap_mb) for rep in reps]
        for i, (rep, fut) in enumerate(zip(reps, futures)):
            rec = fut.result()
            records.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if progress:
                verdict = ",".join(rec["causes"]) or "ok"
                print(
                    f"[{i + 1}/{len(reps)}] {' '.join(rep.args):40s} "
                    f"{rec['proc_wall_s']:7.2f}s  {verdict[:160]}",
                    file=sys.stderr,
                    flush=True,
                )
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["lib_versions"] = sorted(
        {str(r["lib_version"]) for r in records if r.get("lib_version")}
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out_dir / "report.md").write_text(triage.render(records))
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("plan", choices=sorted(PLANS))
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument(
        "--jobs",
        type=int,
        default=isolated.cores(),
        help="reps run side by side, each single-threaded (default: nproc)",
    )
    ap.add_argument(
        "--memcap-mb",
        type=float,
        help="per-rep process-tree RSS safety net (default: total RAM / (2 jobs))",
    )
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    memcap = args.memcap_mb or psutil.virtual_memory().total / 2**20 / (2 * args.jobs)
    records = run_plan(
        PLANS[args.plan](),
        args.out,
        args.jobs,
        TIMEOUT_S,
        memcap,
        args.plan,
        progress=not args.quiet,
    )
    failed = sum(1 for r in records if r["causes"])
    print(
        f"wrote {len(records)} records to {args.out}; {failed} with a failure",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
