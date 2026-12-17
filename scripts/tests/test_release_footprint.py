"""Contracts for the release footprint guards, executed without building a release."""

import contextlib
import http.server
import importlib.util
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import tomllib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("release_footprint", ROOT / "scripts/release_footprint.py")
release_footprint = importlib.util.module_from_spec(SPEC)
sys.modules["release_footprint"] = release_footprint
SPEC.loader.exec_module(release_footprint)

GIB = release_footprint.GIB
MIB = release_footprint.MIB
LIMIT = release_footprint.PYPI_DEFAULT_PROJECT_LIMIT
# What gamfit's PyPI project held when this guard was written (69 releases),
# and one full release's worth of files (seven wheels and the sdist).
PUBLISHED_TODAY = 8_289_947_778
FULL_RELEASE = {f"gamfit-0.2.0-{i}-win_amd64.whl": 32 * MIB for i in range(7)} | {"gamfit-0.2.0.tar.gz": 15 * MIB}


class DepInfoTests(unittest.TestCase):
    def test_every_prerequisite_is_read_including_escaped_spaces(self):
        text = (
            "/t/debug/deps/libgam_x-1.rmeta: crates/gam-x/src/lib.rs crates/gam-x/src/a\\ b.rs\n"
            "\n"
            "crates/gam-x/src/lib.rs:\n"
            "# env-dep:CARGO_PKG_VERSION=0.1\n"
        )
        self.assertEqual(
            release_footprint.parse_dep_info(text),
            {"crates/gam-x/src/lib.rs", "crates/gam-x/src/a b.rs"},
        )

    def test_paths_are_resolved_against_the_tree_and_outside_ones_dropped(self):
        with tempfile.TemporaryDirectory() as scratch:
            scratch = pathlib.Path(scratch).resolve()
            tree = scratch / "gamfit-1.0.0"
            target = scratch / "target" / "debug" / "deps"
            target.mkdir(parents=True)
            (target / "x.d").write_text(
                "out: crates/a/src/lib.rs crates/a/src/../../b/data.bin "
                f"{tree}/crates/c/src/lib.rs /home/.cargo/registry/src/faer/lib.rs\n"
            )
            self.assertEqual(
                release_footprint.read_by_compiler(target.parent.parent, tree),
                {"crates/a/src/lib.rs", "crates/b/data.bin", "crates/c/src/lib.rs"},
            )


class UnreadFileTests(unittest.TestCase):
    def test_manifests_and_package_metadata_need_not_be_compiled(self):
        for path in (
            "Cargo.toml", "Cargo.lock", "pyproject.toml", "PKG-INFO", "README_PYPI.md",
            "LICENSE", "rust-toolchain.toml", "crates/gam-x/Cargo.toml", "gamfit/__init__.py",
        ):
            self.assertTrue(release_footprint.is_packaging_metadata(path, "gamfit", set()), path)

    def test_the_in_tree_build_backend_is_read_by_pip_not_rustc(self):
        pyproject = {"build-system": {"build-backend": "gamfit_version", "backend-path": ["scripts"]}}
        backend = release_footprint.build_backend_files(pyproject)
        self.assertEqual(backend, {"scripts/gamfit_version.py", "scripts/gamfit_version/__init__.py"})
        self.assertTrue(release_footprint.is_packaging_metadata("scripts/gamfit_version.py", "gamfit", backend))
        self.assertFalse(release_footprint.is_packaging_metadata("scripts/other.py", "gamfit", backend))
        self.assertEqual(release_footprint.build_backend_files({}), set())

    def test_test_modules_fixtures_and_benches_are_refused(self):
        members = [
            "Cargo.toml",
            "crates/gam-x/src/lib.rs",
            "crates/gam-x/src/tests.rs",
            "crates/gam-x/tests/data/fixture.csv",
            "crates/gam-x/benches/fit.rs",
            "bench/run.py",
            "gamfit/__init__.py",
        ]
        self.assertEqual(
            release_footprint.unread_files(members, {"crates/gam-x/src/lib.rs"}, "gamfit", set()),
            [
                "bench/run.py",
                "crates/gam-x/benches/fit.rs",
                "crates/gam-x/src/tests.rs",
                "crates/gam-x/tests/data/fixture.csv",
            ],
        )

    def test_modules_of_another_target_ship_and_other_unread_files_do_not(self):
        with tempfile.TemporaryDirectory() as scratch:
            src = pathlib.Path(scratch) / "crates/gam-x/src"
            src.mkdir(parents=True)
            (src / "mod.rs").write_text(
                '#[cfg(target_os = "macos")]\npub(crate) mod metal;\n#[cfg(windows)]\nmod win;\n'
                '#[cfg(all(test, target_os = "linux"))]\nmod probes;\npub mod blas;\n'
            )
            members = [
                f"crates/gam-x/src/{name}"
                for name in ("mod.rs", "metal/mod.rs", "metal/ops.rs", "win.rs", "probes.rs", "metallic.rs")
            ]
            self.assertEqual(
                release_footprint.target_gated(pathlib.Path(scratch), {"crates/gam-x/src/mod.rs"}, members),
                {"crates/gam-x/src/metal/mod.rs", "crates/gam-x/src/metal/ops.rs", "crates/gam-x/src/win.rs"},
            )

    def test_the_sdist_is_listed_relative_to_its_one_top_level_directory(self):
        with tempfile.TemporaryDirectory() as scratch:
            sdist = pathlib.Path(scratch) / "gamfit-1.0.0.tar.gz"
            with tarfile.open(sdist, "w:gz") as archive:
                for name in ("gamfit-1.0.0/Cargo.toml", "gamfit-1.0.0/crates/gam-x/src/tests.rs"):
                    info = tarfile.TarInfo(name)
                    archive.addfile(info, io.BytesIO(b""))
            self.assertEqual(
                release_footprint.sdist_members(sdist),
                ("gamfit-1.0.0", ["Cargo.toml", "crates/gam-x/src/tests.rs"]),
            )


class SdistExcludeTests(unittest.TestCase):
    """The pyproject rules the sdist check enforces on a real build."""

    def setUp(self):
        with (ROOT / "pyproject.toml").open("rb") as handle:
            self.maturin = tomllib.load(handle)["tool"]["maturin"]

    def test_integration_tests_and_test_modules_are_excluded_from_the_sdist(self):
        excluded = {rule["path"] for rule in self.maturin["exclude"] if rule["format"] == "sdist"}
        for rule in ("crates/**/tests/**", "crates/**/tests.rs", "bench/**"):
            self.assertIn(rule, excluded)

    def test_every_kept_test_file_exists_and_is_opened_by_the_library(self):
        # A `!` rule for a file that no longer exists, or that no library
        # source names, would silently re-ship test code.
        for rule in self.maturin["exclude"]:
            if not rule["path"].startswith("!"):
                continue
            pattern = rule["path"][1:]
            matches = sorted(ROOT.glob(pattern))
            self.assertTrue(matches, pattern)
            for path in matches:
                src = path.parent
                named = path.stem if path.name != "test_support.rs" else "test_support"
                users = subprocess.run(
                    ["git", "grep", "-l", "-e", f'include!("{path.name}")', "-e", f"mod {named}", "--", str(src)],
                    cwd=ROOT, capture_output=True, text=True,
                ).stdout.split()
                self.assertTrue(users, f"{path.relative_to(ROOT)} is kept but nothing in {src.relative_to(ROOT)} uses it")

    def test_the_workspace_the_lockfile_describes_ships_whole(self):
        # Cargo.lock lists gam-cli, which the extension does not depend on;
        # without it `locked = true` refuses to build the published sdist.
        self.assertTrue(self.maturin["locked"])
        self.assertIn({"path": "crates/gam-cli/**/*", "format": "sdist"}, self.maturin["include"])
        with (ROOT / "Cargo.toml").open("rb") as handle:
            self.assertEqual(tomllib.load(handle)["workspace"]["members"], ["crates/*"])


class StorageVerdictTests(unittest.TestCase):
    def test_an_upload_that_fits_proceeds(self):
        published = {"gamfit-1.0.0.tar.gz": PUBLISHED_TODAY}
        problems, usage = release_footprint.storage_verdict(published, FULL_RELEASE, LIMIT)
        self.assertEqual(problems, [])
        self.assertIn("of 10.00 GiB", usage)

    def test_an_upload_past_the_limit_is_refused(self):
        problems, _ = release_footprint.storage_verdict({"gamfit-1.0.0.tar.gz": LIMIT - MIB}, FULL_RELEASE, LIMIT)
        self.assertEqual(len(problems), 1)
        self.assertIn("past the limit", problems[0])

    def test_the_next_release_is_judged_by_the_newest_full_one(self):
        # 0.1.274 had two sets of wheels, 614.3 MB. The two releases after it had one, 259.6 MB each.
        def release(version, megabytes, wheel="win_amd64"):
            return {f"gamfit-{version}-cp310-abi3-{wheel}.whl": int((megabytes - 12.9) * 1e6), f"gamfit-{version}.tar.gz": 12_900_000}

        held = release("0.1.274", 614.3) | release("0.1.277", 259.6) | release("0.1.278", 259.6)
        held |= release("0.1.99", int(0.944 * LIMIT / 1e6) - 614.3 - 2 * 259.6)
        after = release_footprint.size_after_release(held, "0.1.279") / LIMIT
        self.assertAlmostEqual(after, 0.944 + 1.05 * 259.6e6 / LIMIT, places=3)
        self.assertLess(after, release_footprint.HEADROOM)
        # Neither a release for Linux alone nor one without its sdist says how large a full one is.
        partial = {"gamfit-0.1.281-cp310-abi3-win_amd64.whl": 9}
        more = held | release("0.1.280", 100, "musllinux_1_2_x86_64") | partial
        self.assertAlmostEqual(release_footprint.size_after_release(more, "0.1.282") / LIMIT, after + 100e6 / LIMIT, places=6)

    def test_a_release_that_has_begun_is_not_counted_twice(self):
        old = {"gamfit-1.0.0.tar.gz": 40, "gamfit-1.0.0-cp310-abi3-win_amd64.whl": 60}
        begun = {"gamfit-1.0.1-cp310-abi3-win_amd64.whl": 60}
        self.assertEqual(release_footprint.size_after_release(old | begun, "1.0.1"), 205)
        self.assertEqual(release_footprint.size_after_release({}, "1.0.0"), 0)

    def test_the_threshold_leaves_room_for_one_more_release(self):
        self.assertGreater((1 - release_footprint.HEADROOM) * LIMIT, sum(FULL_RELEASE.values()))

    def test_files_already_on_the_index_are_not_counted_twice(self):
        # The upload runs with --skip-existing, so a re-run adds nothing.
        published = {"gamfit-1.0.0.tar.gz": LIMIT - sum(FULL_RELEASE.values()), **FULL_RELEASE}
        problems, _ = release_footprint.storage_verdict(published, FULL_RELEASE, LIMIT)
        self.assertEqual(problems, [])

    def test_a_raised_limit_is_honoured(self):
        published = {"gamfit-1.0.0.tar.gz": LIMIT}
        problems, _ = release_footprint.storage_verdict(published, FULL_RELEASE, 20 * GIB)
        self.assertEqual(problems, [])

    def test_a_file_over_the_per_file_limit_is_refused(self):
        problems, _ = release_footprint.storage_verdict({}, {"gamfit-0.2.0-big.whl": 101 * MIB}, LIMIT)
        self.assertEqual(len(problems), 1)
        self.assertIn("refuses files over 100 MiB", problems[0])


@contextlib.contextmanager
def simple_index(total_bytes):
    """A PEP 691 JSON simple index whose gamfit project holds ``total_bytes``, one release of it the size of today's."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/simple/gamfit/" or "application/vnd.pypi.simple.v1+json" not in self.headers["Accept"]:
                self.send_error(404)
                return
            body = json.dumps(
                {
                    "meta": {"api-version": "1.1"},
                    "name": "gamfit",
                    "files": [
                        {"filename": "gamfit-0.9.0.tar.gz", "size": total_bytes - sum(FULL_RELEASE.values()), "yanked": True},
                        *({"filename": f"gamfit-1.0.{i}.tar.gz", "size": 0} for i in range(2)),
                        *({"filename": name.replace("0.2.0", "1.0.2"), "size": size} for name, size in FULL_RELEASE.items()),
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.pypi.simple.v1+json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/simple/"
    finally:
        server.shutdown()
        server.server_close()


def step(workflow: str, name: str) -> str:
    """The `run:` script of a workflow's step, as the runner gets it."""
    text = (ROOT / ".github/workflows" / workflow).read_text()
    match = re.search(rf"- name: {name}\n(?:(?!      - ).*\n)*?        run: \|\n((?:          .*\n|\n)+)", text)
    if match is None:
        raise AssertionError(f"{workflow} has no step {name}")
    return "\n".join(line[10:] for line in match.group(1).splitlines())


BEFORE_BUILDING = ("pypi-wheels.yml", "Refuse a release that would nearly fill the PyPI project")
BEFORE_UPLOADING = ("pypi-upload.yml", "Refuse files that PyPI would refuse for their size")


class ReleaseWorkflowDryRunTests(unittest.TestCase):
    """Run the workflows' guard steps as written, against a mocked index."""

    def dry_run(self, guard, published_bytes, limit_gib=""):
        with tempfile.TemporaryDirectory() as scratch, simple_index(published_bytes) as index:
            work = pathlib.Path(scratch)
            (work / "release-src").symlink_to(ROOT)
            (work / "scripts").symlink_to(ROOT / "scripts")
            dist = work / "dist"
            dist.mkdir()
            # Sparse files: the guard reads sizes, never contents.
            for name, size in FULL_RELEASE.items():
                with (dist / name).open("wb") as handle:
                    handle.truncate(size)
            env = {
                **os.environ,
                "PYPI_INDEX_URL": index,
                "VERSION": "1.0.3",
                "PYPI_PROJECT_SIZE_LIMIT_GIB": limit_gib,
                "PATH": f"{pathlib.Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            }
            return subprocess.run(
                ["bash", "-c", step(*guard)], cwd=work, env=env, capture_output=True, text=True
            )

    def test_a_nearly_full_project_stops_the_release_before_anything_is_built(self):
        result = self.dry_run(BEFORE_BUILDING, int(10.3e9))
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("past the 97% release threshold", result.stderr)

    def test_a_release_that_was_allowed_to_begin_is_finished(self):
        almost = int(release_footprint.HEADROOM * LIMIT - release_footprint.GROWTH * sum(FULL_RELEASE.values()))
        self.assertEqual(self.dry_run(BEFORE_BUILDING, almost).returncode, 0)
        begun = self.dry_run(BEFORE_UPLOADING, almost + 200 * MIB)
        self.assertEqual(begun.returncode, 0, begun.stderr)
        full = self.dry_run(BEFORE_UPLOADING, LIMIT - MIB)
        self.assertNotEqual(full.returncode, 0, full.stdout)

    def test_the_project_as_it_stands_today_releases(self):
        for guard, said in ((BEFORE_BUILDING, "PyPI would hold 7.97 GiB"), (BEFORE_UPLOADING, "PyPI holds 7.72 GiB")):
            result = self.dry_run(guard, PUBLISHED_TODAY)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(said, result.stdout)

    def test_a_limit_recorded_in_the_repository_variable_is_used(self):
        for guard in (BEFORE_BUILDING, BEFORE_UPLOADING):
            result = self.dry_run(guard, LIMIT, limit_gib="20")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("of 20.00 GiB", result.stdout)


class WorkflowWiringTests(unittest.TestCase):
    def job(self, workflow, name):
        text = (ROOT / ".github/workflows" / workflow).read_text()
        body = text[text.index(f"\n  {name}:\n") + 1 :]
        end = re.search(r"\n  [a-z]", body)
        return body[: end.start()] if end else body

    def test_the_guard_runs_after_the_metadata_check_and_before_the_upload(self):
        job = self.job("pypi-upload.yml", "upload")
        check = job.index("twine check --strict")
        guard = job.index(BEFORE_UPLOADING[1])
        upload = job.index("-m twine upload")
        self.assertLess(check, guard)
        self.assertLess(guard, upload)
        self.assertIn("scripts/release_footprint.py", job[: job.index("download-artifact")])

    def test_the_published_sdist_is_footprint_checked_before_it_is_uploaded(self):
        sdist = self.job("pypi-wheels.yml", "sdist")
        self.assertLess(sdist.index("release_footprint.py sdist"), sdist.index("upload-artifact"))

    def test_every_pull_request_that_can_change_the_sdist_checks_it(self):
        workflow = (ROOT / ".github/workflows/release-footprint.yml").read_text()
        self.assertIn("release_footprint.py sdist", workflow)
        for path in ('"crates/**"', '"pyproject.toml"', '"Cargo.lock"', '"scripts/release_footprint.py"'):
            self.assertIn(path, workflow)


if __name__ == "__main__":
    unittest.main()
