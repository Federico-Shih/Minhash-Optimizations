"""Offline policy replay: shipped rules never reuse wrongly, and the CSVs carry the caveat."""

import csv
from collections.abc import Iterator

import pytest

from assignment2 import eval_offline, policy
from assignment2.eval_offline import Grader, ReusePolicy, load_history, load_tasks, replay


@pytest.fixture(scope="module")
def grade() -> Iterator[Grader]:
    with eval_offline.citation_venues():
        yield Grader()


@pytest.mark.parametrize("dataset", ["tickets", "docs", "citations", "hosts"])
def test_shipped_rules_reuse_without_errors(dataset: str, grade: Grader) -> None:
    history, tasks = load_history(dataset), load_tasks(dataset)
    result = replay(dataset, tasks, lambda: ReusePolicy(dataset, history), grade)
    assert result.reused > 0
    assert result.wrong == 0 and result.correct == result.reused


def test_tasks_replay_in_seq_order() -> None:
    seqs = [task["seq"] for task in load_tasks("bugs")]
    assert seqs == sorted(seqs)


class _Recording(ReusePolicy):
    def __init__(self, dataset: str, history: list[dict]) -> None:
        super().__init__(dataset, history)
        self.indexed: list[str] = []

    def add_verified(self, task: dict, answer: dict) -> None:
        self.indexed.append(task["tid"])
        super().add_verified(task, answer)


@pytest.mark.parametrize("passes", [True, False])
def test_only_passed_reuses_are_indexed(passes: bool) -> None:
    history, tasks = load_history("hosts"), load_tasks("hosts")
    made: list[_Recording] = []

    def make() -> ReusePolicy:
        made.append(_Recording("hosts", history))
        return made[-1]

    result = replay("hosts", tasks, make, lambda *_: passes)
    assert result.reused > 0
    assert len(made[0].indexed) == (result.reused if passes else 0)


def test_similarity_only_reuses_wrongly_at_low_threshold(grade: Grader) -> None:
    rows = [r for r in eval_offline.sweep("hosts", grade) if r["threshold"] == "0.30"]
    by_variant = {r["variant"]: r for r in rows}
    assert by_variant["similarity-only"]["wrong"] > 0
    assert by_variant["validator+similarity"]["wrong"] == 0
    assert by_variant["final"]["wrong"] == 0
    assert not any("~" in name for name in policy.RULES)


def test_csvs_start_with_lower_bound_note(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(eval_offline, "THRESHOLDS", [0.5, 1.0])
    eval_offline.main(["policy", "--datasets", "configs", "--out", str(tmp_path)])
    for name, rows in [("policy_summary.csv", 1), ("policy_sweep.csv", 6)]:
        lines = (tmp_path / name).read_text().splitlines()
        assert lines[0] == eval_offline.LOWER_BOUND_NOTE
        table = list(csv.DictReader(lines[1:]))
        assert len(table) == rows
    summary = next(csv.DictReader((tmp_path / "policy_summary.csv").read_text().splitlines()[1:]))
    assert summary["reused_wrong"] == "0"
