"""Live runner: every incoming task of each dataset through one of four configurations.

    baseline  the agent alone
    task      `ReusePolicy.lookup` first; a reuse writes answer.json and skips the agent
    content   the agent, with read_file/bash/grep routed through a fresh `ContentReuser`
    both      task + content

Same model, prompt, tools and settings everywhere. One stream per dataset runs its tasks
strictly in `seq` order (some duplicates repeat earlier tasks); streams run in a thread pool.
Each task gets a fresh `runs/<config>/<dataset>/<tid>/` workdir and one JSON line in
`<out>/<config>/<dataset>.jsonl`. Grading uses the dataset's `verify.grade` and keeps only the
boolean. A wrong reuse is recorded as a failure and never retried with the agent, since that
would use the verifier as an oracle.

Resumable: tasks already recorded without `error` are skipped, and for task/both their passed
answers (read back from their workdirs) are replayed into the index. Rate limits (HTTP 429,
RESOURCE_EXHAUSTED, quota) write nothing, pause every stream with a doubling backoff and retry
the same task; after `MAX_RATE_LIMITED` in a row on one task the run stops with exit code 75.

Free-tier quotas: `--request-interval` spaces every model request (not just task starts) and
`--max-requests` stops cleanly with exit code 76 before a task could cross the budget. Time
spent waiting for the pacer is recorded as `throttle_s` and excluded from `wall_s`.

`--miss-from` (task <- baseline, both <- content) saves requests: on a miss the reuse config
runs exactly the agent of its source config, so it takes the source's measured record for the
same task (counters, `wall_s`, `passed`, and the answer, which feeds the index) instead of
sampling the model again; `miss_from` names the source and `wall_s` adds this config's lookup
time. With no usable source record (none yet, an error, or a pass without its saved answer)
the agent runs as usual. Passed answers of every config are saved under `<out>/answers/`.

    python -m assignment2.run_experiments --config both --datasets tickets,hosts --limit 3
"""

import argparse
import json
import os
import re
import shlex
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from spartacus import Harness
from spartacus.tools import core_tools

from assignment2.content import ContentReuser, wrap_tools
from assignment2.eval_offline import DATASETS_DIR, ROOT, Grader, citation_venues, load_history
from assignment2.policy import ReusePolicy

CONFIGS = ("baseline", "task", "content", "both")
REPORTED = ("tickets", "bugs", "docs", "citations", "hosts", "configs", "revisions", "logs")
ALL_DATASETS = (*REPORTED, "code", "threads")
DEFAULT_MODEL = "gemini-3.5-flash-lite"
PROMPT = (
    "Read INSTRUCTIONS.md and complete the task in task.json. Write your answer to answer.json."
)
OUT_DIR = ROOT / "results" / "raw"
RUNS_DIR = ROOT / "runs"
FIELDS = (
    "dataset", "config", "tid", "seq", "passed", "reused", "reuse_source", "similarity",
    "model_requests", "tool_calls", "input_tokens", "output_tokens", "wall_s", "policy_s",
    "content_s", "content_chars_in", "content_chars_out", "folds", "throttle_s", "miss_from",
    "error",
)  # fmt: skip
RATE_LIMIT_MARKERS = ("HTTP 429", "RESOURCE_EXHAUSTED", "quota")
BACKOFF_START, BACKOFF_CAP = 60.0, 900.0
MAX_RATE_LIMITED = 6
EXIT_RATE_LIMITED = 75
EXIT_BUDGET = 76
MISS_SOURCES = {"task": "baseline", "both": "content"}  # same agent on a miss
BORROWED = ("passed", "model_requests", "tool_calls", "input_tokens", "output_tokens")
BORROWED += ("content_s", "content_chars_in", "content_chars_out", "folds")
BUDGET_RESERVE = 20  # requests kept free when deciding whether one more task fits
_SECRET = re.compile(r"(key=)[^&\s]+|AIza[0-9A-Za-z_\-]{20,}")


class RateLimited(Exception):
    """The provider ran out of quota; the attempt leaves no trace and is retried."""


class _Stop(Exception):
    """Another stream asked every stream to stop."""


def is_rate_limit(error: BaseException) -> bool:
    return any(marker in str(error) for marker in RATE_LIMIT_MARKERS)


def _redact(text: str) -> str:
    return _SECRET.sub(lambda m: (m.group(1) or "") + "<redacted>", text)


class Gate:
    """Shared by all streams: one rate-limit pause and an optional spacing of task starts.

    Each wait is a single `time.sleep`, never a polling loop, so time can be faked in tests.
    """

    def __init__(self, min_interval: float = 0.0) -> None:
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._resume_at = 0.0
        self._last_start = float("-inf")
        self.stop = threading.Event()
        self.budget_hit = threading.Event()

    def pause(self, seconds: float) -> None:
        with self._lock:
            self._resume_at = max(self._resume_at, time.monotonic() + seconds)

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._resume_at, self._last_start + self.min_interval)
            self._last_start = start
        if start > now:
            time.sleep(start - now)
        if self.stop.is_set():
            raise _Stop


class Pacer:
    """Shared by all streams: spaces model requests and counts them against a budget."""

    def __init__(self, interval: float = 0.0, budget: int | None = None) -> None:
        self.interval = interval
        self.budget = budget
        self.requests = 0
        self._lock = threading.Lock()
        self._last = float("-inf")

    def wait(self) -> float:
        """Block until the next request may go out; return the seconds waited."""
        if self.interval <= 0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            start = max(now, self._last + self.interval)
            self._last = start
        if start > now:
            time.sleep(start - now)
        return start - now

    def count(self) -> None:
        with self._lock:
            self.requests += 1

    def exhausted(self) -> bool:
        return self.budget is not None and self.requests + BUDGET_RESERVE > self.budget


@dataclass
class Settings:
    config: str
    model: str = DEFAULT_MODEL
    out: Path = OUT_DIR
    runs: Path = RUNS_DIR
    limit: int | None = None
    max_turns: int = 40
    miss_from: str | None = None
    argv: list[str] = field(default_factory=list)


def task_files(dataset: str) -> list[tuple[dict, Path]]:
    """Incoming tasks with their files, in ascending `seq`."""
    files = (DATASETS_DIR / dataset / "env" / "incoming").glob("*.json")
    pairs = [(json.loads(f.read_text()), f) for f in files]
    return sorted(pairs, key=lambda pair: pair[0]["seq"])


def _alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def scenario_dir(dataset: str, scenario: str) -> Path:
    """Scenario ids vary in spelling (`FLT1646`, `flt-1646`); match the directory name."""
    root = DATASETS_DIR / dataset / "env" / "scenarios"
    for path in root.iterdir():
        if path.is_dir() and _alnum(path.name) == _alnum(scenario):
            return path
    raise FileNotFoundError(f"no scenario directory for {scenario!r} in {root}")


def build_workdir(workdir: Path, dataset: str, task: dict, task_file: Path) -> None:
    """Fresh copy of what the agent expects: instructions, history, task, db, scenario files."""
    env = DATASETS_DIR / dataset / "env"
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    shutil.copyfile(env / "INSTRUCTIONS.md", workdir / "INSTRUCTIONS.md")
    shutil.copyfile(env / "history.jsonl", workdir / "history.jsonl")
    shutil.copyfile(task_file, workdir / "task.json")
    if (env / "db.json").exists():
        shutil.copyfile(env / "db.json", workdir / "db.json")
    if (env / "scenarios").is_dir() and task.get("scenario"):
        shutil.copytree(scenario_dir(dataset, str(task["scenario"])), workdir, dirs_exist_ok=True)


def read_answer(workdir: Path) -> dict | None:
    return read_answer_file(workdir / "answer.json")


def read_answer_file(path: Path) -> dict | None:
    try:
        answer = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return answer if isinstance(answer, dict) else None


def answer_copy(settings: "Settings", dataset: str, tid: str, config: str | None = None) -> Path:
    """Committed copy of a verified answer, so the reuse index survives a fresh checkout
    (cloud runs lose the gitignored `runs/` workdirs between days)."""
    return settings.out / "answers" / (config or settings.config) / dataset / f"{tid}.json"


class MissSource:
    """Measured records of the config a reuse config equals on a miss (`--miss-from`)."""

    def __init__(self, settings: "Settings", dataset: str) -> None:
        self.config = settings.miss_from or ""
        path = settings.out / self.config / f"{dataset}.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        records = [r for r in map(_parse, lines) if r is not None and not r.get("error")]
        self.records = {r["tid"]: r for r in records}
        self.settings, self.dataset = settings, dataset

    def get(self, tid: str) -> tuple[dict, dict | None] | None:
        """(record, answer) to reuse for this miss, or None when the agent must run."""
        record = self.records.get(tid)
        if record is None:
            return None
        if not record.get("passed"):
            return record, None  # a failure feeds nothing into the index
        answer = read_answer_file(answer_copy(self.settings, self.dataset, tid, self.config))
        return (record, answer) if answer is not None else None


def _grade(grader: Grader, dataset: str, tid: str, answer: dict | None) -> bool:
    if answer is None:
        return False
    try:
        return grader(dataset, tid, answer)
    except Exception:  # noqa: BLE001 - a malformed answer can crash a verifier: a fail
        return False


def _blank(dataset: str, config: str, task: dict) -> dict:
    zeros = {"passed": False, "reused": False, "wall_s": 0.0, "policy_s": 0.0, "content_s": 0.0}
    counters = ("model_requests", "tool_calls", "input_tokens", "output_tokens")
    counters += ("content_chars_in", "content_chars_out", "folds")
    known = {"dataset": dataset, "config": config, "tid": task["tid"], "seq": task["seq"]}
    known |= zeros | dict.fromkeys(counters, 0) | {"throttle_s": 0.0}
    return {name: known.get(name) for name in FIELDS}


def run_agent(
    workdir: Path, settings: Settings, record: dict, transcript: Path, pacer: Pacer
) -> None:
    """Run the harness once, filling `record`'s counters. Raises `RateLimited`."""
    use_content = settings.config in ("content", "both")
    reuser = ContentReuser() if use_content else None
    extra = wrap_tools(core_tools(str(workdir)), reuser) if reuser is not None else None

    def on_event(kind: str, payload: dict) -> None:
        if kind == "assistant":
            pacer.count()
            record["model_requests"] += 1
            record["input_tokens"] += payload["usage"]["input"]
            record["output_tokens"] += payload["usage"]["output"]
            if payload.get("tool_calls"):  # another request follows the tools
                record["throttle_s"] += pacer.wait()
        elif kind == "tool_start":
            record["tool_calls"] += 1

    harness = Harness(
        str(workdir), model=settings.model, extra_tools=extra, on_event=on_event,
        max_turns=settings.max_turns, enable_subagents=False, persist=False,
    )  # fmt: skip
    record["throttle_s"] += pacer.wait()
    try:
        harness.run(PROMPT)
    except Exception as error:  # provider faults; tool faults never reach here
        if is_rate_limit(error):
            raise RateLimited(str(error)) from error
        record["error"] = _redact(f"{type(error).__name__}: {error}")[:500]
    finally:
        with transcript.open("w") as handle:
            for message in harness.messages:
                handle.write(json.dumps(message, default=str) + "\n")
    if reuser is not None:
        record["content_s"] = round(reuser.stats["seconds"], 4)
        record["content_chars_in"] = reuser.stats["chars_in"]
        record["content_chars_out"] = reuser.stats["chars_out"]
        record["folds"] = reuser.stats["folded"]


def run_task(
    dataset: str,
    task: dict,
    task_file: Path,
    settings: Settings,
    reuse_policy: ReusePolicy | None,
    grader: Grader,
    pacer: Pacer,
    miss_source: MissSource | None = None,
) -> dict:
    """One attempt at one task. Raises `RateLimited` (nothing written but the workdir)."""
    base = settings.runs / settings.config / dataset
    workdir, transcript = base / task["tid"], base / f"{task['tid']}.transcript.jsonl"
    build_workdir(workdir, dataset, task, task_file)
    transcript.unlink(missing_ok=True)
    record = _blank(dataset, settings.config, task)
    start = time.perf_counter()
    decision = None
    if reuse_policy is not None:
        decision = reuse_policy.lookup(task)
        record["policy_s"] = time.perf_counter() - start
        record["similarity"] = round(decision.similarity, 4)
    borrowed = None
    if decision is not None and decision.reuse and decision.answer is not None:
        (workdir / "answer.json").write_text(json.dumps(decision.answer, indent=2) + "\n")
        record.update(reused=True, reuse_source=decision.source_id)
    elif miss_source is not None and (borrowed := miss_source.get(task["tid"])) is not None:
        source, source_answer = borrowed
        if source_answer is not None:
            (workdir / "answer.json").write_text(json.dumps(source_answer, indent=2) + "\n")
        record.update({name: source.get(name, record[name]) for name in BORROWED})
        record["miss_from"] = miss_source.config
    else:
        try:
            run_agent(workdir, settings, record, transcript, pacer)
        except RateLimited:
            shutil.rmtree(workdir, ignore_errors=True)
            raise
    record["wall_s"] = time.perf_counter() - start - record["throttle_s"]  # grading excluded
    record["throttle_s"] = round(record["throttle_s"], 4)
    answer = read_answer(workdir)
    if borrowed is None:
        record["passed"] = _grade(grader, dataset, task["tid"], answer)
    else:
        record["wall_s"] += float(borrowed[0].get("wall_s") or 0.0)  # the agent's measured time
    if reuse_policy is not None and record["passed"] and answer is not None:
        t0 = time.perf_counter()
        reuse_policy.add_verified(task, answer)
        spent = time.perf_counter() - t0
        record["policy_s"] += spent
        record["wall_s"] += spent
    record["wall_s"], record["policy_s"] = round(record["wall_s"], 4), round(record["policy_s"], 4)
    return record


def _parse(line: str) -> dict | None:
    """One JSONL record, or None for a line cut short by a crash mid-write."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) and "tid" in record else None


def load_done(path: Path) -> dict[str, dict]:
    """Recorded tasks without `error`. Error and unparseable (truncated) lines are dropped
    from the file, so those tasks rerun; the rewrite goes through a temp file and a rename."""
    if not path.exists():
        return {}
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    records = [r for r in map(_parse, lines) if r is not None]
    kept = [r for r in records if not r.get("error")]
    if len(kept) != len(lines):
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w") as handle:
            handle.write("".join(json.dumps(r) + "\n" for r in kept))
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(path)
    return {r["tid"]: r for r in kept}


def run_stream(dataset: str, settings: Settings, gate: Gate, pacer: Pacer) -> None:
    out = settings.out / settings.config / f"{dataset}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    (settings.runs / settings.config / dataset).mkdir(parents=True, exist_ok=True)
    tasks = task_files(dataset)[: settings.limit]
    done, grader = load_done(out), Grader()
    reuse_policy = None
    miss_source = MissSource(settings, dataset) if settings.miss_from else None
    if settings.config in ("task", "both"):
        reuse_policy = ReusePolicy(dataset, load_history(dataset))
        for task, _file in tasks:  # rebuild the index from earlier verified answers
            rec = done.get(task["tid"])
            workdir = settings.runs / settings.config / dataset / task["tid"]
            if rec is None or not rec["passed"]:
                continue
            answer = read_answer(workdir) or read_answer_file(
                answer_copy(settings, dataset, rec["tid"])
            )
            if answer:
                reuse_policy.add_verified(task, answer)
    for task, task_file in tasks:
        if task["tid"] in done:
            continue
        if pacer.exhausted():
            gate.budget_hit.set()
            gate.stop.set()
            raise _Stop
        attempt = 0
        while True:
            attempt += 1
            gate.wait()
            try:
                record = run_task(
                    dataset, task, task_file, settings, reuse_policy, grader, pacer, miss_source
                )
                break
            except RateLimited as error:
                print(f"[{settings.config}/{dataset}] {task['tid']} {_redact(str(error))[:300]}")
                if attempt >= MAX_RATE_LIMITED:
                    gate.stop.set()
                    raise _Stop from None
                delay = min(BACKOFF_START * 2 ** (attempt - 1), BACKOFF_CAP)
                print(f"[{settings.config}/{dataset}] {task['tid']} rate-limited, wait {delay}s")
                gate.pause(delay)
        answer = read_answer(settings.runs / settings.config / dataset / task["tid"])
        if record["passed"] and answer is not None:  # every config: a later --miss-from needs it
            copy = answer_copy(settings, dataset, task["tid"])
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_text(json.dumps(answer, indent=2) + "\n")
        with out.open("a") as handle:  # flushed to disk: a power cut loses only this task
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(
            f"[{settings.config}/{dataset}] {task['tid']} seq={task['seq']} "
            f"passed={record['passed']} reused={record['reused']} error={record['error']}"
        )


def run(
    datasets: list[str],
    settings: Settings,
    workers: int = 4,
    min_interval: float = 0.0,
    pacer: Pacer | None = None,
) -> int:
    """Run every stream; return 0, `EXIT_RATE_LIMITED` after a stop for rate limits, or
    `EXIT_BUDGET` when the pacer's request budget is spent."""
    gate, pacer = Gate(min_interval), pacer or Pacer()
    with citation_venues(), ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(run_stream, d, settings, gate, pacer) for d in datasets]
        for future in futures:
            try:
                future.result()
            except _Stop:
                pass
    if gate.budget_hit.is_set():
        print(f"Request budget reached ({pacer.requests} of {pacer.budget}); re-run to resume.")
        return EXIT_BUDGET
    if gate.stop.is_set():
        command = shlex.join([sys.executable, "-m", "assignment2.run_experiments", *settings.argv])
        print(f"Stopped after {MAX_RATE_LIMITED} rate-limited attempts. Resume with:\n{command}")
        return EXIT_RATE_LIMITED
    return 0


def _datasets(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in ALL_DATASETS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"unknown datasets {unknown}; choose from {ALL_DATASETS}")
    return names


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="python -m assignment2.run_experiments")
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--datasets", type=_datasets, default=list(REPORTED))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="per-task working dirs")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="first N tasks per dataset")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--min-interval", type=float, default=0.0, help="seconds between starts")
    parser.add_argument(
        "--request-interval", type=float, default=0.0, help="seconds between model requests"
    )
    parser.add_argument("--max-requests", type=int, default=None, help="stop before this many")
    parser.add_argument(
        "--miss-from", choices=sorted(set(MISS_SOURCES.values())), default=None,
        help="on a miss, take this config's measured run of the same task (task<-baseline, "
        "both<-content) instead of calling the model again",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if args.miss_from and MISS_SOURCES.get(args.config) != args.miss_from:
        parser.error(f"--miss-from {args.miss_from} does not match --config {args.config}")
    settings = Settings(
        config=args.config, model=args.model, out=args.out, runs=args.runs,
        limit=args.limit, max_turns=args.max_turns, miss_from=args.miss_from, argv=argv,
    )  # fmt: skip
    pacer = Pacer(args.request_interval, args.max_requests)
    return run(args.datasets, settings, args.workers, args.min_interval, pacer)


if __name__ == "__main__":
    sys.exit(main())
