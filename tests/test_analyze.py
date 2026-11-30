"""analyze.py on a tiny synthetic results tree: CSV maths, partial and missing cells, figures."""

import csv
import json
from pathlib import Path

import pytest

from assignment2 import analyze

ROOT = Path(__file__).resolve().parent.parent


def _line(tid: str, passed: bool = True, reused: bool = False, **metrics: object) -> dict:
    row = {"dataset": "", "config": "", "tid": tid, "seq": 0, "passed": passed, "reused": reused,
           "reuse_source": None, "similarity": None, "model_requests": 10, "tool_calls": 8,
           "input_tokens": 1000, "output_tokens": 50, "wall_s": 20.0, "policy_s": 0.0,
           "content_s": 0.0, "content_chars_in": 0, "content_chars_out": 0, "folds": 0,
           "error": None}  # fmt: skip
    row.update(metrics)
    return row


def _write(raw: Path, config: str, dataset: str, lines: list[dict | str]) -> None:
    path = raw / config / f"{dataset}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = [x if isinstance(x, str) else json.dumps(x | {"dataset": dataset, "config": config})
            for x in lines]  # fmt: skip
    path.write_text("\n".join(text) + "\n")


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    _write(raw, "baseline", "tickets", [_line("a"), _line("b"), _line("c", passed=False),
                                        _line("d")])  # fmt: skip
    _write(raw, "task", "tickets", [
        _line("a"),
        _line("b", reused=True, model_requests=0, tool_calls=0, input_tokens=0, wall_s=0.5,
              policy_s=0.5),
        _line("c", passed=False, reused=True, model_requests=0, tool_calls=0, input_tokens=0,
              wall_s=0.5, policy_s=0.5),
        _line("d", error="boom"),  # errored: ignored
        '{"tid": "e", "pass',  # truncated line: ignored
    ])  # fmt: skip
    _write(raw, "content", "hosts", [
        _line("h1", content_chars_in=1000, content_chars_out=400, content_s=0.2),
    ])  # fmt: skip
    return raw


def _rows(raw: Path) -> dict[tuple[str, str], dict]:
    rows = analyze.summary_rows(analyze.load_results(raw))
    return {(r["dataset"], r["config"]): r for r in rows}


def test_summary_maths(raw: Path) -> None:
    rows = _rows(raw)
    base, task = rows[("tickets", "baseline")], rows[("tickets", "task")]
    assert base["tasks"] == 4 and base["accuracy"] == 0.75
    assert base["total_input_tokens"] == 4000 and base["mean_wall_s"] == 20.0
    assert task["tasks"] == 3 and task["reused"] == 2 and task["wrong_reuses"] == 1
    assert task["accuracy"] == pytest.approx(2 / 3) and task["reuse_rate"] == pytest.approx(2 / 3)
    assert task["total_model_requests"] == 10 and task["mean_input_tokens"] == pytest.approx(
        1000 / 3
    )
    # Compared on a, b, c only: tokens 1000 vs 3000, wall 21 vs 60, accuracy 2/3 vs 2/3.
    assert task["compared"] == 3
    assert task["input_tokens_change_pct"] == pytest.approx(100 * (1000 - 3000) / 3000)
    assert task["wall_s_change_pct"] == pytest.approx(100 * (21 - 60) / 60)
    assert task["wall_s_saved"] == pytest.approx(39)
    assert task["accuracy_change_pp"] == 0
    assert task["policy_s_change_pct"] is None  # baseline spends no policy time
    assert task["minhash_s"] == pytest.approx(1.0)
    assert base["input_tokens_change_pct"] == 0


def test_missing_and_partial_cells(raw: Path) -> None:
    rows = _rows(raw)
    assert set(rows) == {(d, c) for d in ("tickets", "hosts") for c in analyze.CONFIGS}
    assert rows[("tickets", "both")]["status"] == "missing"
    assert rows[("tickets", "both")]["accuracy"] is None
    assert rows[("tickets", "baseline")]["status"] == "partial"  # 4 of 70 incoming tasks
    hosts = rows[("hosts", "content")]
    assert hosts["content_saving_pct"] == pytest.approx(60)
    assert hosts["compared"] == 0 and hosts["input_tokens_change_pct"] is None


def test_main_writes_csv_and_figures(raw: Path, tmp_path: Path) -> None:
    summary, figures = tmp_path / "summary.csv", tmp_path / "figures"
    offline = ROOT / "results" / "offline"
    argv = ["--raw", str(raw), "--offline", str(offline), "--summary", str(summary),
            "--figures", str(figures)]  # fmt: skip
    assert analyze.main(argv) == 0
    with summary.open() as handle:
        rows = list(csv.DictReader(handle))
    task = next(r for r in rows if r["dataset"] == "tickets" and r["config"] == "task")
    assert task["input_tokens_change_pct"] == "-66.6667"
    assert task["wrong_reuses"] == "1" and task["policy_s_change_pct"] == ""
    names = {p.name for p in figures.glob("*.png")}
    assert names == {"efficiency_vs_correctness.png", "threshold_impact.png",
                     "across_datasets.png", "overhead_vs_savings.png",
                     "content_savings.png"}  # fmt: skip


def test_empty_or_absent_inputs_do_not_crash(tmp_path: Path) -> None:
    argv = ["--raw", str(tmp_path / "nope"), "--offline", str(tmp_path / "nope"),
            "--summary", str(tmp_path / "s.csv"), "--figures", str(tmp_path / "f")]  # fmt: skip
    assert analyze.main(argv) == 0
    assert not (tmp_path / "s.csv").exists()
    _write(tmp_path / "raw", "baseline", "bugs", [_line("x")])
    argv[1] = str(tmp_path / "raw")
    assert analyze.main(argv) == 0
    assert (tmp_path / "s.csv").exists() and (tmp_path / "f" / "across_datasets.png").exists()


def test_committed_smoke_results_summarize() -> None:
    rows = _rows(ROOT / "results" / "smoke")
    assert {r["config"] for r in rows.values() if r["tasks"] == 3} == set(analyze.CONFIGS)
    assert all(rows[(d, c)]["compared"] == 3 for d in ("tickets", "hosts") for c in analyze.CONFIGS)


def test_limit_keeps_the_first_tasks_per_dataset(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write(raw, "baseline", "tickets", [_line("early", seq=30), _line("late", seq=31)])
    results = analyze.load_results(raw)
    capped = {(r["dataset"], r["config"]): r for r in analyze.summary_rows(results, 30)}
    assert capped[("tickets", "baseline")]["tasks"] == 1
    assert capped[("tickets", "baseline")]["expected"] == 30
    full = {(r["dataset"], r["config"]): r for r in analyze.summary_rows(results, 0)}
    assert full[("tickets", "baseline")]["tasks"] == 2
    assert full[("tickets", "baseline")]["expected"] == 70


def test_borrowed_rounds_and_noise(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write(raw, "baseline", "hosts", [_line("a", seq=1), _line("b", seq=20, input_tokens=3000)])
    _write(raw, "task", "hosts", [_line("a", seq=1, miss_from="baseline"),
                                  _line("b", seq=20, reused=True, input_tokens=0)])  # fmt: skip
    _write(raw, "content", "hosts", [_line("a", seq=1, input_tokens=1100),
                                     _line("b", seq=20, input_tokens=3000)])  # fmt: skip
    _write(raw, "both", "hosts", [_line("a", seq=1, input_tokens=900), _line("b", seq=20)])
    _write(raw / "repeat", "baseline", "hosts", [_line("a", seq=1, input_tokens=1200)])
    results = analyze.load_results(raw)
    task = next(r for r in analyze.summary_rows(results) if r["config"] == "task")
    assert (task["borrowed"], task["reused"], task["fresh_runs"]) == (1, 1, 0)
    rounds = {(r["round"], r["config"]): r for r in analyze.round_rows(results)}
    assert rounds[(15, "baseline")]["tasks"] == 1 and rounds[(30, "baseline")]["tasks"] == 2
    assert rounds[(30, "task")]["input_tokens_change_pct"] == pytest.approx(-75)
    (noise,) = analyze.noise_rows(results, analyze.load_results(raw / "repeat"))
    assert noise["tasks"] == 1
    assert noise["repeat_input_tokens_change_pct"] == pytest.approx(20)
    assert noise["content_input_tokens_change_pct"] == pytest.approx(10)
    assert noise["both_input_tokens_change_pct"] == pytest.approx(-10)
