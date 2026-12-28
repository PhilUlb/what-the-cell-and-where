"""Run ordinary project checks in fresh subprocesses and save actual outcomes."""

import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from .io_helper import _sha256, _write_json
from .path_helper import CHECKS_DIR, LAB_ROOT
from .provenance_helper import source_paths


def run_implementation_checks(output_dir=CHECKS_DIR):
    """Run Ruff lint/format and unittest checks without defining notebook tests."""
    commands = [
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "scripts",
            "tests",
            "01_data_preparation.ipynb",
            "02_tests.ipynb",
        ],
        [
            sys.executable,
            "-m",
            "ruff",
            "format",
            "--check",
            "scripts",
            "tests",
            "01_data_preparation.ipynb",
            "02_tests.ipynb",
        ],
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    ]
    report = {
        "status": "running",
        "checked_at": datetime.now(UTC).isoformat(),
        "commands": [],
        "source_files": {
            name: _sha256(LAB_ROOT / name)
            for name in [
                *source_paths(),
                *[
                    path.relative_to(LAB_ROOT).as_posix()
                    for path in sorted((LAB_ROOT / "tests").glob("*.py"))
                ],
            ]
        },
    }
    output = Path(output_dir) / "implementation_checks.json"
    for command in commands:
        result = subprocess.run(
            command, cwd=LAB_ROOT, capture_output=True, text=True, check=False
        )
        report["commands"].append(
            {
                "argv": command,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        )
        if result.returncode:
            report["status"] = "failed"
            _write_json(output, report)
            raise RuntimeError(
                f"Implementation check failed: {' '.join(command)}\n{result.stdout}{result.stderr}"
            )
    count = re.search(r"Ran (\d+) tests?", report["commands"][-1]["stderr"])
    report.update(status="passed", tests_run=int(count.group(1)) if count else None)
    _write_json(output, report)
    return report
