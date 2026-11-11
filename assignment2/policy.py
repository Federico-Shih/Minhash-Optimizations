"""Task-level reuse: decide whether a new task repeats an already-solved one.

Why this shape: MinHash/LSH only *retrieves* similar earlier tasks cheaply. The decision
is made by two stricter checks, because a wrong answer caused by reuse is a failure:

1. a per-dataset validator (`Rule.key`) must give the same key for the task and the
   candidate, i.e. the fields the dataset's own validation rule grades must agree;
2. the exact Jaccard similarity of the shingle sets must reach the threshold.

When a key is *sufficient* (it fully determines the answer), `Rule.text` is a canonical
rendering of the key itself, so any true duplicate scores 1.0 however it was worded, and
the threshold is 1.0. That recovers paraphrases (raw Jaccard near 0.2) safely. When the key
is not sufficient, the prose carries a cue, so raw text similarity must also be high.

Calibration guard: for non-sufficient rules the threshold is raised above the most
similar pair of history records that share a key but have different answers. Those pairs
are the published hard negatives and sit in `history.jsonl`, so this needs no withheld data.

Only the standard library and `minhash` are imported; nothing here reads task answers
other than those passed to `add_verified` after the runner's verifier passed.
"""

import json
import re
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

from assignment2.minhash import LSHIndex, jaccard, shingles, signature

Key = tuple[Hashable, ...]
CALIBRATION_MARGIN = 0.08


@dataclass
class Decision:
    reuse: bool
    answer: dict | None
    source_id: str | None
    similarity: float
    reason: str  # no-candidate | key-mismatch | below-threshold | unkeyable | reused


@dataclass
class Rule:
    key: Callable[[dict], Key | None]  # None: cannot validate, never reuse
    text: Callable[[dict], str]  # what gets shingled
    answer: Callable[[dict], dict | None]  # verified answer from a history record
    key_sufficient: bool
    threshold: float


def _alnum(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def _corpus_key(rec: dict) -> Key | None:
    scenario = _alnum(rec.get("scenario")).upper()
    kind = str(rec.get("kind") or "").strip().lower()
    if not scenario or not kind:
        return None
    return (scenario, kind, _alnum(rec.get("target")))


def _corpus_text(rec: dict) -> str:
    key = _corpus_key(rec)
    if key is None:
        return ""
    scenario, kind, target = key
    return f"scenario {scenario} kind {kind} target {target or 'none'}"


def _answer_field(rec: dict) -> dict | None:
    answer = rec.get("answer")
    return answer if isinstance(answer, dict) else None


CORPUS_RULE = Rule(_corpus_key, _corpus_text, _answer_field, key_sufficient=True, threshold=1.0)

_NON_KEY_FIELDS = {
    "answer", "verdict", "category", "resolution_id", "root_cause", "component",
    "duplicate_of", "seq", "tid", "hid", "id", "received", "filed",
}  # fmt: skip
_PROSE_LEN = 60


def _is_prose(value: str) -> bool:
    return len(value) > _PROSE_LEN or "\n" in value


def _generic_key(rec: dict) -> Key | None:
    """Every short scalar field except ids, dates and answer fields, as sorted pairs."""
    items = []
    for name, value in sorted(rec.items()):
        if name in _NON_KEY_FIELDS or name.endswith(("_id", "_at", "_date")):
            continue
        if isinstance(value, str) and not _is_prose(value):
            items.append((name, value.strip().lower()))
        elif isinstance(value, (int, float, bool)):
            items.append((name, value))
    return tuple(items) or None


def _generic_text(rec: dict) -> str:
    prose = sorted(
        (v for k, v in rec.items() if isinstance(v, str) and k not in _NON_KEY_FIELDS),
        key=len,
        reverse=True,
    )
    return " ".join(prose[:2])


GENERIC_RULE = Rule(_generic_key, _generic_text, _answer_field, key_sufficient=False, threshold=0.9)

_CORPUS_DATASETS = ("hosts", "configs", "code", "threads", "revisions", "logs")
RULES: dict[str, Rule] = {name: CORPUS_RULE for name in _CORPUS_DATASETS}


def rule_for(dataset: str, sample: dict | None = None) -> Rule:
    """Registered rule, else corpus rule if records have scenario and kind, else generic."""
    if dataset in RULES:
        return RULES[dataset]
    if sample is not None and "scenario" in sample and "kind" in sample:
        return CORPUS_RULE
    return GENERIC_RULE


@dataclass
class _Entry:
    key: Key
    shingle_set: frozenset[str]
    answer: dict


def _same_answer(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


class ReusePolicy:
    def __init__(self, dataset: str, history: list[dict], threshold: float | None = None) -> None:
        self.dataset = dataset
        self.rule = rule_for(dataset, history[0] if history else None)
        self._index = LSHIndex()
        self._entries: dict[str, _Entry] = {}
        for rec in history:
            self._add(str(rec.get("hid") or rec.get("tid")), rec, self.rule.answer(rec))
        self.threshold = self._effective_threshold(threshold)

    def _add(self, source_id: str, rec: dict, answer: dict | None) -> None:
        key = self.rule.key(rec)
        if key is None or answer is None or source_id in self._entries:
            return
        shingle_set = shingles(self.rule.text(rec))
        if not shingle_set:
            return
        self._entries[source_id] = _Entry(key, shingle_set, answer)
        self._index.add(source_id, signature(shingle_set))

    def _effective_threshold(self, override: float | None) -> float:
        base = self.rule.threshold if override is None else override
        if self.rule.key_sufficient or override is not None:
            return base
        # Same key but different answers in history = published hard negatives.
        entries = list(self._entries.values())
        worst = 0.0
        for i, a in enumerate(entries):
            for b in entries[i + 1 :]:
                if a.key == b.key and not _same_answer(a.answer, b.answer):
                    worst = max(worst, jaccard(a.shingle_set, b.shingle_set))
        return max(base, worst + CALIBRATION_MARGIN) if worst else base

    def lookup(self, task: dict) -> Decision:
        key = self.rule.key(task)
        shingle_set = shingles(self.rule.text(task))
        if key is None or not shingle_set:
            return Decision(False, None, None, 0.0, "unkeyable")
        candidates = self._index.query(signature(shingle_set))
        if not candidates:
            return Decision(False, None, None, 0.0, "no-candidate")
        best_id, best_sim = None, -1.0
        for cid, _estimate in candidates:
            entry = self._entries[str(cid)]
            if entry.key != key:
                continue
            sim = jaccard(shingle_set, entry.shingle_set)
            if sim > best_sim:
                best_id, best_sim = str(cid), sim
        if best_id is None:
            return Decision(False, None, None, 0.0, "key-mismatch")
        if best_sim < self.threshold:
            return Decision(False, None, best_id, best_sim, "below-threshold")
        return Decision(True, self._entries[best_id].answer, best_id, best_sim, "reused")

    def add_verified(self, task: dict, answer: dict) -> None:
        """Index a solved task. Call only after the verifier passed."""
        self._add(str(task["tid"]), task, answer)
