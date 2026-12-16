"""Write the failures in python-reports/*.xml to a log, as the rows nextest prints.

The aggregate job of test.yml reads Rust and Python failures with one pattern.
"""

import glob
import os
import sys
import xml.etree.ElementTree as ET

rows = []
for path in sorted(glob.glob("python-reports/*.xml")):
    try:
        cases = list(ET.parse(path).getroot().iter("testcase"))
    except ET.ParseError:
        # A job killed mid-write leaves a cut-off report: that is a failure too.
        rows.append(f"FAIL [   0.000s] python::{path} report-unreadable")
        continue
    for case in cases:
        bad = [child.tag for child in case if child.tag in ("failure", "error")]
        if bad:
            status = "FAIL" if bad[0] == "failure" else "ABORT"
            source = case.get("file") or (case.get("classname") or "?").replace(".", "/")
            seconds = float(case.get("time") or 0)
            rows.append(f"{status} [{seconds:8.3f}s] python::{source} {case.get('name')}")

os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True)
with open(sys.argv[1], "w") as log:
    log.writelines(row + "\n" for row in rows)
print(f"{len(rows)} Python failure(s)")
