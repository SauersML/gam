"""Take the compiled extension out of the wheel in dist/: workflow_tasks.py extract_maturin_wheel DIR"""

import glob
import pathlib
import shutil
import sys
import zipfile


def extract_maturin_wheel(out_dir_arg="gamfit"):
    wheels = sorted(glob.glob("dist/*.whl"))
    if not wheels:
        sys.exit("maturin produced no wheel under dist/")
    wheel = wheels[-1]
    out_dir = pathlib.Path(out_dir_arg)
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as zf:
        matches = [
            m for m in zf.namelist()
            if m.startswith("gamfit/_rust") and (m.endswith(".so") or m.endswith(".pyd"))
        ]
        if not matches:
            sys.exit(f"no _rust*.so found inside {wheel}")
        for member in matches:
            target = out_dir / pathlib.Path(member).name
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"extracted {target}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "extract_maturin_wheel":
        sys.exit(__doc__)
    extract_maturin_wheel(sys.argv[2])
