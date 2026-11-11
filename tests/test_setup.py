"""Environment checks: pinned harness importable, and the provided dataset suite still passes."""

import inspect
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_spartacus_importable() -> None:
    import spartacus

    assert spartacus is not None


def test_harness_accepts_extra_tools() -> None:
    from spartacus import Harness

    assert "extra_tools" in inspect.signature(Harness).parameters


def test_provided_dataset_suite_passes() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "assignment2/datasets/tests",
            "-t",
            ".",
        ],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
