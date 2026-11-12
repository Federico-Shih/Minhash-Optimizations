"""Live smoke test: the runner's wiring against the real model, before any full run.

`--limit 3` on tickets and hosts in all four configs, written to `results/smoke/`. This is a
wiring check, not a pilot: it proves that requests are made and counted, that answers are
graded, and that nothing errors. The runner is resumable, so a rerun only redoes missing or
errored tasks. The offline test re-checks the committed lines without calling the API.
"""

import json
from pathlib import Path

import pytest

from assignment2 import run_experiments as rx

SMOKE_DIR = rx.ROOT / "results" / "smoke"
SMOKE_RUNS = rx.RUNS_DIR / "smoke"
DATASETS = ("tickets", "hosts")
LIMIT = 3


def smoke_lines(out: Path = SMOKE_DIR) -> list[dict]:
    lines = []
    for config in rx.CONFIGS:
        for dataset in DATASETS:
            path = out / config / f"{dataset}.jsonl"
            if path.exists():
                lines += [json.loads(row) for row in path.read_text().splitlines() if row]
    return lines


def check_smoke(lines: list[dict]) -> None:
    """The acceptance lines of T4.2."""
    assert len(lines) == len(rx.CONFIGS) * len(DATASETS) * LIMIT
    for line in lines:
        older = [f for f in rx.FIELDS if f != "miss_from"]  # committed before these fields
        assert list(line) in (list(rx.FIELDS), older, [f for f in older if f != "throttle_s"])
        assert not line["error"], line
        if not line["reused"]:
            assert line["model_requests"] > 0 and line["input_tokens"] > 0, line
    for dataset in DATASETS:
        baseline = [r for r in lines if r["config"] == "baseline" and r["dataset"] == dataset]
        assert any(r["passed"] for r in baseline), f"no baseline pass on {dataset}"


@pytest.mark.live
def test_live_smoke() -> None:
    for config in rx.CONFIGS:
        argv = ["--config", config, "--datasets", ",".join(DATASETS), "--limit", str(LIMIT)]
        argv += ["--out", str(SMOKE_DIR), "--runs", str(SMOKE_RUNS)]
        assert rx.main([*argv, "--workers", str(len(DATASETS))]) == 0
    check_smoke(smoke_lines())


def test_committed_smoke_results() -> None:
    lines = smoke_lines()
    if not lines:
        pytest.skip("no smoke results yet; run the live test")
    check_smoke(lines)
