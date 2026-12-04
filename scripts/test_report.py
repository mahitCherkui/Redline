"""Run the test suite with coverage and write reports/tests.json (read by `redline tailor`).

    python scripts/test_report.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def main() -> int:
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        junit, cov = Path(tmp) / "junit.xml", Path(tmp) / "coverage.json"
        cmd = [sys.executable, "-m", "pytest", "-q", "--cov=redline", f"--cov-report=json:{cov}",
               f"--junitxml={junit}"]
        code = subprocess.call(cmd)
        suite = ET.parse(junit).getroot()
        suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
        assert suite is not None
        total, failures, errors, skipped = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
        pct = round(json.loads(cov.read_text())["totals"]["percent_covered"])
    out = {"passed": total - failures - errors - skipped, "failed": failures + errors, "skipped": skipped,
           "coverage_pct": pct, "command": "pytest --cov=redline"}
    (reports / "tests.json").write_text(json.dumps(out))
    print(json.dumps(out))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
