"""Offline evaluation, no model and no API calls.

`policy`: replay each dataset's incoming tasks in `seq` order through `ReusePolicy`. A reused
answer is graded by the dataset's own `verify.grade`; only the boolean pass/fail is kept.
No agent runs here, so a task that is not reused has no verified answer and is not indexed;
reused tasks that pass are indexed with `add_verified`, exactly as the runner would. Reuse
counts are therefore a lower bound on what the live run can reuse.

The sweep compares three variants over thresholds 0.05..1.00, to show why the validator is
needed: `similarity-only` (raw task text, no key check), `validator+similarity` (raw text
plus the key check) and `final` (the shipped rules, threshold overridden).

    python -m assignment2.eval_offline policy [--datasets tickets bugs ...]
"""

import argparse
import copy
import csv
import importlib.util
import json
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType

from assignment2 import policy
from assignment2.policy import ReusePolicy, Rule

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "assignment2" / "datasets"
OUT_DIR = ROOT / "results" / "offline"
DATASETS = (
    "tickets", "bugs", "docs", "citations",
    "hosts", "configs", "code", "threads", "revisions", "logs",
)  # fmt: skip
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 21)]
VARIANTS = ("similarity-only", "validator+similarity", "final")
LOWER_BOUND_NOTE = (
    "# Offline replay, no model: non-reused tasks are never indexed (no verified answer), "
    "so reuse counts are a lower bound on the live run."
)
# What a person would compare without a validator: the task's own prose.
RAW_FIELDS = {
    "tickets": ("subject", "body"),
    "bugs": ("title", "body", "stacktrace"),
    "docs": ("title", "body"),
    "citations": ("raw",),
}
CORPUS_RAW_FIELDS = ("subject", "body")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_history(dataset: str) -> list[dict]:
    return _jsonl(DATASETS_DIR / dataset / "env" / "history.jsonl")


def load_tasks(dataset: str) -> list[dict]:
    """Incoming tasks in ascending `seq`: some duplicates repeat earlier tasks."""
    files = (DATASETS_DIR / dataset / "env" / "incoming").glob("*.json")
    return sorted((json.loads(f.read_text()) for f in files), key=lambda t: t["seq"])


@contextmanager
def citation_venues() -> Iterator[None]:
    """Use the citations rule with db.json's venue aliases (see policy.citation_rule), then
    restore the default so other callers of `policy.RULES` are unaffected."""
    db = json.loads((DATASETS_DIR / "citations" / "env" / "db.json").read_text())
    default = policy.RULES["citations"]
    policy.RULES["citations"] = policy.citation_rule(db["venues"])
    try:
        yield
    finally:
        policy.RULES["citations"] = default


def _load_verifier(dataset: str) -> ModuleType:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    path = DATASETS_DIR / dataset / "verify.py"
    spec = importlib.util.spec_from_file_location(f"_verify_{dataset}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Grader:
    """Pass/fail of an answer through `verify.grade`, cached per (dataset, tid, answer)."""

    def __init__(self) -> None:
        self._verifiers: dict[str, ModuleType] = {}
        self._cache: dict[tuple[str, str, str], bool] = {}

    def __call__(self, dataset: str, tid: str, answer: dict) -> bool:
        key = (dataset, tid, json.dumps(answer, sort_keys=True))
        if key not in self._cache:
            if dataset not in self._verifiers:
                self._verifiers[dataset] = _load_verifier(dataset)
            checks = self._verifiers[dataset].grade(tid, answer)
            self._cache[key] = all(passed for passed, _detail in checks.values())
        return self._cache[key]


@dataclass
class Replay:
    tasks: int = 0
    reused: int = 0
    correct: int = 0
    wrong: int = 0


def replay(
    dataset: str,
    tasks: list[dict],
    make_policy: Callable[[], ReusePolicy],
    grade: Callable[[str, str, dict], bool],
) -> Replay:
    """One pass over the stream; passed reuses are indexed so later duplicates can hit."""
    reuse_policy, result = make_policy(), Replay(tasks=len(tasks))
    for task in tasks:
        decision = reuse_policy.lookup(task)
        if not decision.reuse or decision.answer is None:
            continue
        result.reused += 1
        if grade(dataset, task["tid"], decision.answer):
            result.correct += 1
            reuse_policy.add_verified(task, decision.answer)
        else:
            result.wrong += 1
    return result


def _raw_text(dataset: str) -> Callable[[dict], str]:
    names = RAW_FIELDS.get(dataset, CORPUS_RAW_FIELDS)
    return lambda rec: "\n".join(str(rec.get(n) or "") for n in names)


def variant_rule(dataset: str, variant: str) -> Rule:
    """The shipped rule, or a weaker one for comparison. Weaker variants are never shipped."""
    rule = policy.rule_for(dataset)
    if variant == "final":
        return rule
    key = rule.key if variant == "validator+similarity" else (lambda rec: ("any",))
    return Rule(key, _raw_text(dataset), rule.answer, key_sufficient=False, threshold=1.0)


@contextmanager
def _registered(name: str, rule: Rule) -> Iterator[str]:
    """ReusePolicy looks rules up by dataset name, so register the variant briefly."""
    policy.RULES[name] = rule
    try:
        yield name
    finally:
        del policy.RULES[name]


def _with_threshold(base: ReusePolicy, threshold: float) -> ReusePolicy:
    """A fresh copy of a policy built with an explicit threshold (so no calibration ran)."""
    fresh = copy.deepcopy(base)
    fresh.threshold = threshold
    return fresh


def sweep(dataset: str, grade: Callable[[str, str, dict], bool]) -> list[dict]:
    history, tasks, rows = load_history(dataset), load_tasks(dataset), []
    for variant in VARIANTS:
        with _registered(f"{dataset}~{variant}", variant_rule(dataset, variant)) as name:
            base = ReusePolicy(name, history, threshold=1.0)  # signing history is the slow part
            for t in THRESHOLDS:
                r = replay(dataset, tasks, partial(_with_threshold, base, t), grade)
                rows.append(
                    {"dataset": dataset, "variant": variant, "threshold": f"{t:.2f}",
                     "tasks": r.tasks, "reused": r.reused, "wrong": r.wrong}
                )  # fmt: skip
    return rows


def summary(dataset: str, grade: Callable[[str, str, dict], bool]) -> dict:
    history, tasks = load_history(dataset), load_tasks(dataset)
    threshold = ReusePolicy(dataset, history).threshold
    r = replay(dataset, tasks, lambda: ReusePolicy(dataset, history), grade)
    return {
        "dataset": dataset, "tasks": r.tasks, "reused": r.reused, "reused_correct": r.correct,
        "reused_wrong": r.wrong, "reuse_rate": f"{r.reused / r.tasks:.3f}" if r.tasks else "0.000",
        "threshold": f"{threshold:.3f}",
    }  # fmt: skip


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        handle.write(LOWER_BOUND_NOTE + "\n")
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_policy(datasets: list[str], out_dir: Path = OUT_DIR) -> list[dict]:
    grade = Grader()
    with citation_venues():
        summaries = [summary(d, grade) for d in datasets]
        sweep_rows = [row for d in datasets for row in sweep(d, grade)]
    write_csv(out_dir / "policy_summary.csv", summaries)
    write_csv(out_dir / "policy_sweep.csv", sweep_rows)
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m assignment2.eval_offline")
    sub = parser.add_subparsers(dest="command", required=True)
    pol = sub.add_parser("policy", help="replay incoming tasks through ReusePolicy")
    pol.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    pol.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    if args.command == "policy":
        for row in run_policy(args.datasets, args.out):
            print(", ".join(f"{k}={v}" for k, v in row.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
