"""Runner wiring with a scripted fake model: no API calls."""

import json
from pathlib import Path

import pytest
import spartacus.provider

from assignment2 import run_experiments as rx
from assignment2.policy import ReusePolicy

USAGE = {"input": 100, "output": 7}


class FakeModel:
    """Reads `reads` one per turn, then writes answer.json, then stops."""

    def __init__(
        self, reads: tuple[str, ...] = ("task.json",), fail: list[Exception] | None = None
    ):
        self.reads = reads
        self.fail: list[Exception] = fail or []  # raised, in order, by the first calls
        self.calls = 0
        self.seen: list[list[dict]] = []

    def __call__(self, model: str, system: str, messages: list, tools: list | None = None) -> dict:
        self.calls += 1
        if self.fail:
            raise self.fail.pop(0)
        self.seen.append([dict(m) for m in messages])
        step = sum(1 for m in messages if m["role"] == "assistant")
        if step < len(self.reads):
            call = {"name": "read_file", "args": {"path": self.reads[step]}}
        elif step == len(self.reads):
            content = json.dumps({"answer": "fake"})
            call = {"name": "write_file", "args": {"path": "answer.json", "content": content}}
        else:
            return {"text": "done", "tool_calls": [], "usage": USAGE}
        return {"text": "", "tool_calls": [call], "usage": USAGE}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    model = FakeModel()
    monkeypatch.setattr(spartacus.provider, "complete", model)
    return model


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(rx.time, "sleep", slept.append)
    return slept


def _run(tmp: Path, config: str, datasets: str, limit: int) -> int:
    argv = ["--config", config, "--datasets", datasets, "--limit", str(limit)]
    return rx.main(
        [*argv, "--out", str(tmp / "out"), "--runs", str(tmp / "runs"), "--workers", "1"]
    )


def _lines(tmp: Path, config: str, dataset: str) -> list[dict]:
    path = tmp / "out" / config / f"{dataset}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _first_tids(dataset: str, n: int) -> list[str]:
    return [task["tid"] for task, _ in rx.task_files(dataset)[:n]]


def test_record_workdir_metrics_and_schema(tmp_path: Path, fake: FakeModel) -> None:
    assert _run(tmp_path, "baseline", "citations", 1) == 0
    tid = _first_tids("citations", 1)[0]
    workdir = tmp_path / "runs" / "baseline" / "citations" / tid
    names = {p.name for p in workdir.iterdir()}
    assert {"INSTRUCTIONS.md", "history.jsonl", "task.json", "db.json", "answer.json"} <= names
    assert not (workdir / ".spartacus").exists()
    assert json.loads((workdir / "task.json").read_text())["tid"] == tid
    [line] = _lines(tmp_path, "baseline", "citations")
    assert tuple(line) == rx.FIELDS
    assert line["tid"] == tid and line["passed"] is False and line["reused"] is False
    assert (line["model_requests"], line["tool_calls"]) == (3, 2)
    assert (line["input_tokens"], line["output_tokens"]) == (300, 21)
    assert line["error"] is None and line["similarity"] is None and line["wall_s"] >= 0
    transcript = tmp_path / "runs" / "baseline" / "citations" / f"{tid}.transcript.jsonl"
    assert len(transcript.read_text().splitlines()) == 6  # user, 3 assistant, 2 tool


def test_corpus_workdir_has_scenario_files(tmp_path: Path, fake: FakeModel) -> None:
    assert _run(tmp_path, "baseline", "hosts", 1) == 0
    task, _ = rx.task_files("hosts")[0]
    workdir = tmp_path / "runs" / "baseline" / "hosts" / task["tid"]
    scenario = rx.scenario_dir("hosts", task["scenario"])
    for path in scenario.rglob("*"):
        if path.is_file():
            assert (workdir / path.relative_to(scenario)).read_text() == path.read_text()
    assert not (workdir / "db.json").exists()


def test_scenario_spelling_is_normalised() -> None:
    assert rx.scenario_dir("hosts", "flt1646").name == "FLT-1646"
    assert rx.scenario_dir("hosts", "FLT-1646").name == "FLT-1646"


def test_resume_skips_recorded_tasks_and_reruns_errors(tmp_path: Path, fake: FakeModel) -> None:
    fake.fail = [RuntimeError("HTTP 400 from provider: bad request")]
    assert _run(tmp_path, "baseline", "tickets", 2) == 0
    first = _lines(tmp_path, "baseline", "tickets")
    assert [r["tid"] for r in first] == _first_tids("tickets", 2)
    assert "HTTP 400" in first[0]["error"] and first[1]["error"] is None
    calls = fake.calls
    assert _run(tmp_path, "baseline", "tickets", 3) == 0
    assert fake.calls - calls == 6  # the errored task and the new third task, 3 calls each
    lines = _lines(tmp_path, "baseline", "tickets")
    assert sorted(r["tid"] for r in lines) == sorted(_first_tids("tickets", 3))
    assert all(r["error"] is None for r in lines)


def test_resume_drops_truncated_last_line_and_reruns(tmp_path: Path, fake: FakeModel) -> None:
    assert _run(tmp_path, "baseline", "tickets", 2) == 0
    path = tmp_path / "out" / "baseline" / "tickets.jsonl"
    good, last = path.read_text().splitlines()
    path.write_text(good + "\n" + last[: len(last) // 2])  # power cut mid-write, no newline
    calls = fake.calls
    assert _run(tmp_path, "baseline", "tickets", 2) == 0
    assert fake.calls - calls == 3  # only the truncated task reran
    lines = _lines(tmp_path, "baseline", "tickets")
    assert [r["tid"] for r in lines] == _first_tids("tickets", 2)
    assert lines[0] == json.loads(good)
    assert not path.with_suffix(".jsonl.tmp").exists()


def test_load_done_skips_non_object_lines(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text('{"tid": "a", "error": null}\n[1, 2]\n"text"\n{"tid": "b", "err\n')
    assert list(rx.load_done(path)) == ["a"]
    assert path.read_text() == '{"tid": "a", "error": null}\n'


def test_task_config_skips_agent_on_duplicate(tmp_path: Path, fake: FakeModel) -> None:
    assert _run(tmp_path, "task", "hosts", 3) == 0  # the third hosts task repeats history
    lines = _lines(tmp_path, "task", "hosts")
    assert [r["reused"] for r in lines] == [False, False, True]
    reused = lines[2]
    assert reused["passed"] is True and reused["model_requests"] == 0 and reused["tool_calls"] == 0
    assert reused["reuse_source"] and reused["similarity"] == 1.0
    assert fake.calls == 6
    workdir = tmp_path / "runs" / "task" / "hosts" / reused["tid"]
    assert json.loads((workdir / "answer.json").read_text())


def test_resume_replays_verified_answers(
    tmp_path: Path, fake: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(tmp_path, "task", "hosts", 3) == 0
    indexed: list[str] = []
    original = ReusePolicy.add_verified

    def recording(self: ReusePolicy, task: dict, answer: dict) -> None:
        indexed.append(task["tid"])
        original(self, task, answer)

    monkeypatch.setattr(ReusePolicy, "add_verified", recording)
    assert _run(tmp_path, "task", "hosts", 4) == 0
    assert indexed[0] == _first_tids("hosts", 3)[2]  # replayed before any new task ran
    assert len(_lines(tmp_path, "task", "hosts")) == 4


def test_content_config_feeds_reuse_on_second_read(tmp_path: Path, fake: FakeModel) -> None:
    task, _ = rx.task_files("hosts")[0]
    files = sorted((rx.scenario_dir("hosts", task["scenario"]) / "inventory").iterdir())
    fake.reads = tuple(f"inventory/{p.name}" for p in files[:2])
    assert _run(tmp_path, "content", "hosts", 1) == 0
    tool_texts = [m["text"] for m in fake.seen[-1] if m["role"] == "tool"]
    assert not tool_texts[0].startswith("[reuse]")
    assert tool_texts[1].startswith("[reuse]")
    [line] = _lines(tmp_path, "content", "hosts")
    assert line["folds"] == 1 and line["content_chars_out"] < line["content_chars_in"]
    assert line["content_s"] >= 0


def test_rate_limit_retries_same_task(tmp_path: Path, fake: FakeModel, sleeps: list[float]) -> None:
    fake.fail = [RuntimeError("HTTP 429 from host: RESOURCE_EXHAUSTED")] * 2
    assert _run(tmp_path, "baseline", "tickets", 1) == 0
    [line] = _lines(tmp_path, "baseline", "tickets")
    assert line["tid"] == _first_tids("tickets", 1)[0] and line["error"] is None
    assert line["model_requests"] == 3  # metrics from the successful attempt only
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0]


def test_six_rate_limits_exit_75_then_resume(
    tmp_path: Path, fake: FakeModel, sleeps: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    fake.fail = [RuntimeError("HTTP 429 from host: quota exceeded")] * 6
    assert _run(tmp_path, "baseline", "tickets", 2) == rx.EXIT_RATE_LIMITED
    assert _lines(tmp_path, "baseline", "tickets") == []
    assert "assignment2.run_experiments" in capsys.readouterr().out
    tid = _first_tids("tickets", 1)[0]
    assert not (tmp_path / "runs" / "baseline" / "tickets" / tid).exists()
    assert _run(tmp_path, "baseline", "tickets", 2) == 0
    assert [r["tid"] for r in _lines(tmp_path, "baseline", "tickets")] == _first_tids("tickets", 2)


def test_gate_pause_and_interval(sleeps: list[float]) -> None:
    gate = rx.Gate(min_interval=5.0)
    gate.wait()
    gate.wait()
    assert len(sleeps) == 1 and 4.0 < sleeps[0] <= 5.0
    gate.pause(60)
    gate.wait()
    assert sleeps[-1] > 55


def test_secrets_are_redacted() -> None:
    text = rx._redact("bad url ?key=abc123&x=1 and AIza" + "x" * 30)
    assert "abc123" not in text and "AIza" not in text


def test_pacer_spaces_requests_and_excludes_wait_from_wall(
    tmp_path: Path, fake: FakeModel, sleeps: list[float]
) -> None:
    argv = ["--config", "baseline", "--datasets", "tickets", "--limit", "1", "--workers", "1"]
    argv += ["--out", str(tmp_path / "out"), "--runs", str(tmp_path / "runs")]
    assert rx.main([*argv, "--request-interval", "7"]) == 0
    # 3 requests, 2 gaps; the faked sleep leaves the clock still, so the 2nd wait is 2 slots
    assert sleeps == [pytest.approx(7, abs=0.1), pytest.approx(14, abs=0.1)]
    [line] = _lines(tmp_path, "baseline", "tickets")
    assert line["throttle_s"] == pytest.approx(sum(sleeps), abs=0.01)
    assert line["wall_s"] < 1.0  # the fake sleeps cost nothing; pacing is not task time


def test_budget_stops_before_next_task_then_resumes(tmp_path: Path, fake: FakeModel) -> None:
    budget = rx.BUDGET_RESERVE + 4  # room for one 3-request task, not two
    argv = ["--config", "baseline", "--datasets", "tickets", "--limit", "3", "--workers", "1"]
    argv += ["--out", str(tmp_path / "out"), "--runs", str(tmp_path / "runs")]
    assert rx.main([*argv, "--max-requests", str(budget)]) == rx.EXIT_BUDGET
    assert len(_lines(tmp_path, "baseline", "tickets")) == 2  # 0 then 3 requests used
    assert rx.main(argv) == 0
    assert len(_lines(tmp_path, "baseline", "tickets")) == 3


def test_nightly_stages_keep_configs_on_the_same_tasks() -> None:
    from assignment2 import nightly

    plan = nightly.stages((15, 30))
    assert [s[0] for s in plan[:4]] == ["baseline", "task", "content", "both"]
    assert {s[1] for s in plan[:4]} == {15} and plan[7][1] == 30
    assert plan[2][2] == plan[3][2] == nightly.FILE_DATASETS
    # the record datasets get content and both after both rounds, in the same order
    extra = [(c, n, d) for c, n, d, sub in plan[8:12]]
    assert extra == [
        ("content", 15, nightly.RECORD_DATASETS), ("both", 15, nightly.RECORD_DATASETS),
        ("content", 30, nightly.RECORD_DATASETS), ("both", 30, nightly.RECORD_DATASETS),
    ]  # fmt: skip
    assert set(nightly.RECORD_DATASETS) | set(nightly.FILE_DATASETS) == set(rx.REPORTED)
    assert plan[-1] == ("baseline", 15, nightly.FILE_DATASETS, nightly.REPEAT)
    assert all(sub is None for *_, sub in plan[:-1])


def test_nightly_repeat_stage_writes_apart(
    tmp_path: Path, fake: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    from assignment2 import nightly

    monkeypatch.setattr(nightly, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(nightly, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(nightly, "stages", lambda rounds: [
        ("baseline", 1, ("hosts",), None), ("baseline", 1, ("hosts",), nightly.REPEAT),
    ])  # fmt: skip
    assert nightly.main(["--request-interval", "0"]) == 0
    repeat = tmp_path / "out" / nightly.REPEAT / "baseline" / "hosts.jsonl"
    assert len(_lines(tmp_path, "baseline", "hosts")) == 1
    assert len(repeat.read_text().splitlines()) == 1
    assert fake.calls == 6  # the repeat ran the agent again


def test_resume_replays_answers_without_workdirs(
    tmp_path: Path, fake: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    assert _run(tmp_path, "task", "hosts", 3) == 0
    shutil.rmtree(tmp_path / "runs")  # a fresh cloud checkout has no workdirs
    indexed: list[str] = []
    original = ReusePolicy.add_verified

    def recording(self: ReusePolicy, task: dict, answer: dict) -> None:
        indexed.append(task["tid"])
        original(self, task, answer)

    monkeypatch.setattr(ReusePolicy, "add_verified", recording)
    assert _run(tmp_path, "task", "hosts", 4) == 0
    assert indexed[0] == _first_tids("hosts", 3)[2]


def _miss_from(tmp: Path, config: str, source: str, datasets: str, limit: int) -> int:
    argv = ["--config", config, "--datasets", datasets, "--limit", str(limit)]
    argv += ["--miss-from", source, "--out", str(tmp / "out"), "--runs", str(tmp / "runs")]
    return rx.main([*argv, "--workers", "1"])


def test_miss_from_reuses_source_runs_without_model_calls(tmp_path: Path, fake: FakeModel) -> None:
    assert _run(tmp_path, "baseline", "hosts", 3) == 0
    calls = fake.calls
    assert _miss_from(tmp_path, "task", "baseline", "hosts", 3) == 0
    assert fake.calls == calls  # two misses borrowed, the duplicate reused
    base, task = _lines(tmp_path, "baseline", "hosts"), _lines(tmp_path, "task", "hosts")
    assert tuple(task[0]) == rx.FIELDS
    assert [r["reused"] for r in task] == [False, False, True]
    for mine, theirs in zip(task[:2], base[:2], strict=True):
        assert mine["miss_from"] == "baseline" and mine["config"] == "task"
        for name in rx.BORROWED:
            assert mine[name] == theirs[name]
        assert mine["wall_s"] >= theirs["wall_s"]
    assert task[2]["miss_from"] is None and task[2]["model_requests"] == 0


def test_miss_from_feeds_borrowed_pass_into_index(
    tmp_path: Path, fake: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    tid = _first_tids("tickets", 1)[0]
    task, _ = rx.task_files("tickets")[0]
    source = rx._blank("tickets", "baseline", task) | {"passed": True, "model_requests": 9}
    (tmp_path / "out" / "baseline").mkdir(parents=True)
    (tmp_path / "out" / "baseline" / "tickets.jsonl").write_text(json.dumps(source) + "\n")
    answer = {"answer": "saved"}
    copy = tmp_path / "out" / "answers" / "baseline" / "tickets" / f"{tid}.json"
    copy.parent.mkdir(parents=True)
    copy.write_text(json.dumps(answer))
    indexed: list[dict] = []
    monkeypatch.setattr(ReusePolicy, "add_verified", lambda self, t, a: indexed.append(a))
    assert _miss_from(tmp_path, "task", "baseline", "tickets", 1) == 0
    assert fake.calls == 0 and indexed == [answer]
    [line] = _lines(tmp_path, "task", "tickets")
    assert line["passed"] is True and line["model_requests"] == 9
    saved = tmp_path / "out" / "answers" / "task" / "tickets" / f"{tid}.json"
    assert json.loads(saved.read_text()) == answer


def test_miss_from_runs_agent_when_pass_has_no_saved_answer(
    tmp_path: Path, fake: FakeModel
) -> None:
    task, _ = rx.task_files("tickets")[0]
    source = rx._blank("tickets", "baseline", task) | {"passed": True}
    (tmp_path / "out" / "baseline").mkdir(parents=True)
    (tmp_path / "out" / "baseline" / "tickets.jsonl").write_text(json.dumps(source) + "\n")
    assert _miss_from(tmp_path, "task", "baseline", "tickets", 1) == 0
    [line] = _lines(tmp_path, "task", "tickets")
    assert fake.calls > 0 and line["miss_from"] is None and line["model_requests"] > 0


def test_miss_from_must_match_config(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _miss_from(tmp_path, "task", "content", "hosts", 1)
