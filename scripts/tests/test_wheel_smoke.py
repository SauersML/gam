"""Contracts for the installed-wheel smoke gate, executed without building a wheel."""

import importlib.util
import pathlib
import re
import subprocess
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("wheel_smoke", ROOT / "scripts/wheel_smoke.py")
wheel_smoke = importlib.util.module_from_spec(SPEC)
sys.modules["wheel_smoke"] = wheel_smoke
SPEC.loader.exec_module(wheel_smoke)

EXT = [".cpython-312-x86_64-linux-gnu.so", ".abi3.so", ".so"]
DIST_INFO = "gamfit-0.1.276.dist-info"


class CompleteSetTests(unittest.TestCase):
    FULL = [
        "gamfit-0.1.277.tar.gz",
        "gamfit-0.1.277-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
        "gamfit-0.1.277-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
        "gamfit-0.1.277-cp310-abi3-musllinux_1_2_x86_64.whl",
        "gamfit-0.1.277-cp310-abi3-musllinux_1_2_aarch64.whl",
        "gamfit-0.1.277-cp310-abi3-macosx_10_12_x86_64.whl",
        "gamfit-0.1.277-cp310-abi3-macosx_11_0_arm64.whl",
        "gamfit-0.1.277-cp310-abi3-win_amd64.whl",
    ]

    ALL = ["source", *wheel_smoke.FAMILIES]

    def problems(self, names, families=ALL):
        return wheel_smoke.incomplete_set(names, families, "0.1.277")

    def test_each_file_is_the_whole_upload_of_its_own_family(self):
        self.assertEqual(self.problems(self.FULL), [])
        for name, family in zip(self.FULL, self.ALL, strict=True):
            self.assertEqual(self.problems([name], [family]), [])

    def test_each_missing_file_is_named(self):
        for missing in self.FULL:
            names = [name for name in self.FULL if name != missing]
            self.assertEqual(len(self.problems(names)), 1, missing)
        self.assertEqual(self.problems([], ["macos-aarch64"]), ["expected one macos-aarch64 wheel of 0.1.277, found 0"])

    def test_a_second_wheel_a_stray_file_and_another_version_are_refused(self):
        second = "gamfit-0.1.277-cp314-cp314t-win_amd64.whl"
        self.assertIn("expected one windows-x64 wheel of 0.1.277, found 2", self.problems([*self.FULL, second]))
        self.assertEqual(self.problems([*self.FULL, "notes.txt"]), ["unexpected file notes.txt"])
        old = "gamfit-0.1.276-cp310-abi3-win_amd64.whl"
        self.assertEqual(
            self.problems([old], ["windows-x64"]),
            ["expected one windows-x64 wheel of 0.1.277, found 0", f"unexpected file {old}"],
        )

    def test_the_upload_runs_it_before_twine_uploads(self):
        workflow = (ROOT / ".github/workflows/pypi-upload.yml").read_text()
        self.assertLess(workflow.index("wheel_smoke.py complete dist"), workflow.index("twine upload"))


class PyprojectMatrixTests(unittest.TestCase):
    def setUp(self):
        self.project = wheel_smoke._pyproject()["project"]

    def test_advertised_versions_are_contiguous_from_the_requires_python_floor(self):
        versions = wheel_smoke.classifier_python_versions(self.project)
        floor = wheel_smoke.requires_python_floor(self.project)
        self.assertEqual(versions[0], floor)
        minors = [int(v.split(".")[1]) for v in versions]
        self.assertEqual(minors, list(range(minors[0], minors[-1] + 1)))

    def test_every_advertised_version_is_installed_on_the_reference_family(self):
        versions = wheel_smoke.classifier_python_versions(self.project)
        matrix = wheel_smoke.build_matrix(["linux-x86_64"], self.project)["include"]
        self.assertEqual([lane["python"] for lane in matrix], versions)

    def test_the_workflows_read_the_matrix_from_the_command_line(self):
        # The workflows run the CLI, not build_matrix: it must read the
        # [project] table itself.
        script = ROOT / "scripts/wheel_smoke.py"
        args = ["matrix", "--families", "linux-x86_64"]
        done = subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_every_family_brackets_the_range_with_the_floor_on_lowest_requirements(self):
        versions = wheel_smoke.classifier_python_versions(self.project)
        matrix = wheel_smoke.build_matrix(list(wheel_smoke.FAMILIES), self.project)["include"]
        for family in wheel_smoke.FAMILIES:
            lanes = {lane["python"]: lane["resolution"] for lane in matrix if lane["family"] == family}
            self.assertEqual(lanes[versions[0]], "lowest", family)
            self.assertEqual(lanes[versions[-1]], "highest", family)

    def test_floor_that_disagrees_with_requires_python_is_refused(self):
        project = dict(self.project, **{"requires-python": ">=3.9"})
        with self.assertRaisesRegex(ValueError, "disagrees with requires-python"):
            wheel_smoke.build_matrix(["linux-x86_64"], project)

    def test_every_family_is_built_and_uploaded(self):
        workflow = (ROOT / ".github/workflows/pypi-wheels.yml").read_text()
        built = set()
        for prefix, context, targets in (
            ("linux", "matrix", ("x86_64", "aarch64")),
            ("musllinux", "matrix", ("x86_64", "aarch64")),
            ("macos", "env", ("x86_64", "aarch64")),
            ("windows", "matrix", ("x64",)),
        ):
            self.assertRegex(workflow, rf"name: wheels-{prefix}-\$\{{\{{ {context}\.")
            built |= {f"{prefix}-{target}" for target in targets}
        self.assertEqual(built, set(wheel_smoke.FAMILIES))
        asked = [name for line in re.findall(r"\n      families: (.*)", workflow) for name in re.findall(r"[a-z]+-\w+", line)]
        self.assertEqual(set(asked), set(wheel_smoke.FAMILIES))


class RequirementTests(unittest.TestCase):
    def test_extras_are_not_runtime_requirements(self):
        requires = [
            "numpy>=1.26",
            'pandas>=2.0 ; extra == "pandas"',
            "nvidia-cublas-cu12<13,>=12.0 ; (platform_system == 'Linux' and platform_machine == 'x86_64') and extra == 'cuda'",
        ]
        self.assertEqual(wheel_smoke.runtime_requirements(requires), {"numpy"})

    def test_unconditional_marker_is_refused_not_guessed(self):
        with self.assertRaisesRegex(ValueError, "environment marker"):
            wheel_smoke.runtime_requirements(["tomli>=2 ; python_version < '3.11'"])

    def test_closure_follows_transitive_runtime_requirements(self):
        graph = {"gamfit": ["numpy>=1.26", "Foo_Bar"], "numpy": None, "foo-bar": ["numpy"]}
        closure = wheel_smoke.requirement_closure("gamfit", graph.__getitem__)
        self.assertEqual(closure, {"gamfit", "numpy", "foo-bar"})


class WheelContentTests(unittest.TestCase):
    def test_package_sources_marker_and_extension_are_clean(self):
        paths = [
            "gamfit/__init__.py",
            "gamfit/_rust.pyi",
            "gamfit/py.typed",
            "gamfit/_rust.abi3.so",
            "gamfit/__pycache__/_api.cpython-312.pyc",
            f"{DIST_INFO}/METADATA",
            f"{DIST_INFO}/licenses/LICENSE",
            f"{DIST_INFO}/sboms/gam-pyffi.cyclonedx.json",
        ]
        self.assertEqual(wheel_smoke.stray_wheel_files(paths, DIST_INFO, EXT), [])

    def test_auditwheel_vendored_libraries_are_part_of_a_repaired_wheel(self):
        vendored = ["gamfit.libs/libgcc_s-f685abf1.so.1", "gamfit.libs/libgomp-a34b3233.so.1.0.0"]
        self.assertEqual(wheel_smoke.stray_wheel_files(vendored, DIST_INFO, EXT), [])
        not_libraries = ["gamfit.libs/NOTES.txt", "gamfit.libs/nested/libz.so.1"]
        self.assertEqual(wheel_smoke.stray_wheel_files(not_libraries, DIST_INFO, EXT), not_libraries)

    def test_stray_files_are_reported(self):
        stray = [
            "tests/test_fit.py",
            "gamfit/tests/data/fixture.csv",
            "gamfit/src/lib.rs",
            "gamfit/examples/demo.ipynb",
            "gamfit/nested/_rust.abi3.so",
            "gamfit/_other.abi3.so",
            "README.md",
        ]
        self.assertEqual(wheel_smoke.stray_wheel_files(stray, DIST_INFO, EXT), stray)


class WorkflowWiringTests(unittest.TestCase):
    def test_pypi_upload_waits_for_the_installed_wheel_smoke_test(self):
        workflow = (ROOT / ".github/workflows/pypi-upload.yml").read_text()
        upload = workflow[workflow.index("\n  upload:") :]
        needs = upload[: upload.index("runs-on:")]
        self.assertIn("needs: smoke", needs)
        self.assertIn("(needs.smoke.result == 'success' || inputs.families == 'source')", needs)
        self.assertRegex(upload, r"twine check --strict dist/\*")

    def test_the_source_package_is_uploaded_after_every_wheel(self):
        # With the sdist on PyPI, pip compiles the release wherever its wheel is missing.
        workflow = (ROOT / ".github/workflows/pypi-wheels.yml").read_text()
        self.assertNotIn("twine", workflow)
        uploads = set(re.findall(r"\n  (upload-[a-z-]+):", workflow)) - {"upload-sdist"}
        last = workflow[workflow.index("\n  upload-sdist:") :]
        self.assertEqual(set(re.findall(r"needs\.(upload-[a-z-]+)\.result == 'success'", last)), uploads)
        self.assertEqual(set(re.findall(r"upload-[a-z-]+", last[: last.index("if:")])) - {"upload-sdist"}, uploads)

    def test_smoke_jobs_run_the_shared_script_without_the_package_checkout(self):
        for name in ("pypi-upload.yml", "wheel-nightly.yml"):
            workflow = (ROOT / ".github/workflows" / name).read_text()
            smoke = workflow[workflow.index("\n  smoke:") :]
            self.assertIn("sparse-checkout: |\n            scripts/wheel_smoke.py", smoke, name)
            self.assertRegex(smoke, r"wheel_smoke\.py run ", name)
            self.assertIsNone(re.search(r"pip install[^\n]*\.\[", smoke), name)


if __name__ == "__main__":
    unittest.main()
