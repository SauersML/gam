"""Run accounting of the quality suite.

The suite writes one JSON record per case to `$QUALITY_RESULTS`. The file first
says `complete: false`; only a session that finished every collected case turns
that to true, so a run that was killed cannot be read as a pass. A skipped case
counts as a failure, and so does a case that recorded no measurement.

Each failure also says whether it is gam's: a missed limit, an error gam raised,
an invalid prediction, or a worker that died. Anything else (a missing package, a
reference tool that fails, a mistake in the case) means that nothing was measured.
A case that broke off is marked, because the checks after that point are missing.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections.abc import Generator
from pathlib import Path
from typing import Any

import gamfit
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from quality_harness import InvalidPrediction, Quality  # noqa: E402


@pytest.fixture
def quality(request: pytest.FixtureRequest) -> Generator[Quality, None, None]:
    measured = Quality()
    yield measured
    request.node.user_properties.append(("quality", json.dumps(measured.records)))


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> Generator[None, Any, Any]:
    measured = pyfuncitem.funcargs.get("quality")
    assert isinstance(measured, Quality), "a quality case takes the `quality` fixture"
    ended = False
    try:
        result = yield
        ended = True
        measured.finish()
    except Exception as error:
        package = Path(gamfit.__file__).parent
        raised_by_gam = isinstance(error, InvalidPrediction) or type(error).__module__.startswith("gamfit") or any(
            package in Path(frame.filename).parents for frame in traceback.extract_tb(error.__traceback__)
        )
        pyfuncitem.user_properties.append(("gam_failed", raised_by_gam or (ended and bool(measured.failures))))
        raise
    finally:
        pyfuncitem.user_properties.append(("ended", ended))
    return result


class _Account:
    """Lives on the xdist controller, or on the only process without xdist."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.started = time.time()
        # The commit the engine was built from, which need not be the checkout's.
        self.engine = gamfit.build_info().get("commit")
        self.collected: set[str] = set()
        self.uncollected: list[str] = []
        self.cases: dict[str, dict[str, Any]] = {}
        self.write(complete=False)

    def write(self, *, complete: bool) -> None:
        document = {
            "complete": complete,
            "engine": self.engine,
            "seconds": round(time.time() - self.started, 1),
            "unfinished": self.uncollected + sorted(self.collected - {k for k, v in self.cases.items() if v["finished"]}),
            "cases": [{"case": name, **case} for name, case in sorted(self.cases.items())],
        }
        self.path.write_text(json.dumps(document, indent=1) + "\n")

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.failed:
            self.uncollected.append(f"{report.nodeid} (cannot be loaded)")

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.collected.update(item.nodeid for item in session.items)

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node: Any, ids: list[str]) -> None:
        self.collected.update(ids)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        case = self.cases.setdefault(
            report.nodeid,
            {"outcome": "passed", "finished": False, "ended": False, "gam_failed": False, "seconds": 0.0, "message": "", "records": []},
        )
        case["seconds"] = round(case["seconds"] + report.duration, 2)
        if report.outcome != "passed":
            case["outcome"] = "failed"
            case["message"] = str(report.longrepr)[-4000:]
            if "crashed while running" in case["message"]:
                case["gam_failed"] = True
                case["message"] += "\n(a case over --timeout ends its worker the same way)"
        # A worker that died reports its case once, as "???".
        if report.when in ("teardown", "???"):
            case["finished"] = True
            for name, value in report.user_properties:
                if name == "quality":
                    case["records"] = json.loads(str(value))
                elif name in ("gam_failed", "ended"):
                    case[name] = bool(value)
        self.write(complete=False)

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        finished = {name for name, case in self.cases.items() if case["finished"]}
        complete = bool(self.collected) and self.collected == finished and not self.uncollected and exitstatus in (0, 1)
        self.write(complete=complete)
        if not complete or any(case["outcome"] != "passed" for case in self.cases.values()):
            session.exitstatus = max(int(session.exitstatus), 1)


def pytest_configure(config: pytest.Config) -> None:
    path = os.environ.get("QUALITY_RESULTS")
    if path and not hasattr(config, "workerinput"):
        config.pluginmanager.register(_Account(Path(path)), "quality-account")
