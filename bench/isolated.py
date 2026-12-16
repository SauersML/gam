"""Run one benchmark worker in a subprocess, with its memory and time watched.

Used by ``convergence_fuzz`` and ``pvalue_calibration``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
POLL_S = 0.05

# One thread in every BLAS / OpenMP / Rayon pool, so several workers can run side by side.
# gamfit's ndarray products run on matrixmultiply's own pool, hence MATMUL_NUM_THREADS.
THREAD_ENV: dict[str, str] = {
    "RAYON_NUM_THREADS": "1",
    "MATMUL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _tree(proc: psutil.Process) -> list[psutil.Process]:
    try:
        return [proc, *proc.children(recursive=True)]
    except psutil.Error:
        return [proc]


def _sample(procs: list[psutil.Process]) -> tuple[float, int]:
    rss = 0.0
    threads = 0
    for p in procs:
        try:
            rss += p.memory_info().rss / 2**20
            threads += p.num_threads()
        except psutil.Error:
            continue
    return rss, threads


def cores() -> int:
    """The cores this process may use, which on a shared machine are fewer than it has."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


@dataclasses.dataclass(frozen=True)
class Policed:
    """What one policed worker subprocess left behind.

    ``status`` is ``"ok"`` when the process exited on its own (whatever its
    return code), else the safety net that killed it: ``"timeout"`` or
    ``"memcap"``. ``stdout`` holds everything the worker printed before it
    exited or was killed, so a worker that streams one ``RESULT`` line per unit
    of work keeps the units it finished.
    """

    status: str
    returncode: int | None
    stdout: str
    stderr: str
    wall_s: float
    peak_tree_rss_mb: float
    peak_threads: int


def police(
    cmd: list[str],
    cwd: str,
    timeout_s: float,
    memcap_mb: float,
    env_extra: dict[str, str] | None = None,
) -> Policed:
    """Run ``cmd`` single-threaded under the harness safety net.

    The process tree's RSS and thread count are sampled every ``POLL_S``; the
    whole tree is killed the first time its RSS exceeds ``memcap_mb`` or its
    wall time exceeds ``timeout_s``. Output goes to unnamed temporary files
    rather than pipes, so a worker that prints a lot never blocks on a full
    pipe while the driver is polling.
    """
    env = {**os.environ, **THREAD_ENV}
    env.pop("PYTHONPATH", None)
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    with (
        tempfile.TemporaryFile("w+") as out,
        tempfile.TemporaryFile("w+") as err,
    ):
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdout=out, stderr=err, text=True
        )
        ps = psutil.Process(proc.pid)
        peak_tree_rss = 0.0
        peak_threads = 0
        status = "ok"
        while proc.poll() is None:
            rss, n_threads = _sample(_tree(ps))
            peak_tree_rss = max(peak_tree_rss, rss)
            peak_threads = max(peak_threads, n_threads)
            elapsed = time.perf_counter() - t0
            if rss > memcap_mb:
                status = "memcap"
            elif elapsed > timeout_s:
                status = "timeout"
            if status != "ok":
                for p in reversed(_tree(ps)):
                    try:
                        p.kill()
                    except psutil.Error:
                        pass
                break
            time.sleep(POLL_S)
        proc.wait()
        wall = time.perf_counter() - t0
        out.seek(0)
        err.seek(0)
        return Policed(
            status=status,
            returncode=proc.returncode,
            stdout=out.read(),
            stderr=err.read(),
            wall_s=wall,
            peak_tree_rss_mb=peak_tree_rss,
            peak_threads=peak_threads,
        )


def run_isolated(
    cmd: list[str],
    cwd: str,
    timeout_s: float,
    memcap_mb: float,
    env_extra: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run one worker subprocess under :func:`police`.

    The worker must print one ``RESULT {json}`` line. Returns that object with
    the harness fields added: ``status`` (the worker's own, or ``timeout`` /
    ``memcap`` when the safety net killed the process tree, or ``crash`` when
    it exited without a RESULT line), ``returncode``, ``proc_wall_s``,
    ``peak_tree_rss_mb``, ``peak_threads``, ``load_start``/``load_end`` and,
    for any status but ``ok``, ``stderr_tail``.
    """
    load_start = os.getloadavg()
    run = police(cmd, cwd, timeout_s, memcap_mb, env_extra)
    status = run.status
    rec: dict[str, Any] = {}
    if status == "ok":
        for line in run.stdout.splitlines():
            if line.startswith("RESULT "):
                rec = json.loads(line[len("RESULT ") :])
        if not rec:
            status = "crash"
        else:
            status = str(rec.get("status", "error"))
    rec.update(
        status=status,
        returncode=run.returncode,
        proc_wall_s=run.wall_s,
        peak_tree_rss_mb=run.peak_tree_rss_mb,
        peak_threads=run.peak_threads,
        load_start=list(load_start),
        load_end=list(os.getloadavg()),
    )
    if status != "ok":
        rec["stderr_tail"] = run.stderr[-2000:]
    return rec


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
        )
    except OSError:
        return None
    return out.stdout.strip() or None
