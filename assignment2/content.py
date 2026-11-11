"""Content-level reuse: fold a near-duplicate tool output into an exact diff.

Why: corpus tasks make the agent read many files that are copies of one another up to a
few planted lines (host inventories, environment configs, policy revisions). Every copy
costs input tokens on every later model request. If the model has already seen one file in
full, the next can be shown as "that file, with exactly these lines different".

Why it stays safe: MinHash over number-masked shingles only *finds* a candidate reference,
because masked similarity is what makes the copies look alike. What the model is shown is
an exact line diff of the raw text, so every differing number, identifier and value appears
verbatim, and the fold is lossless (`reconstruct` inverts it). A reference is always an
output passed through in full, so it is text the model has really seen. When the diff is
not much shorter than the output (logs: similar up to numbers, different on every line),
the output passes through unchanged.
"""

import dataclasses
import difflib
import hashlib
import re
import time
from typing import Any

from assignment2.minhash import LSHIndex, jaccard, shingles, signature

_NUMBERED = re.compile(r"(\d+)\t")
_ENTRY = re.compile(r"([-+] )?(\d+)\t(.*)", re.DOTALL)
_MAIN_ARG = {"read_file": "path", "bash": "command", "grep": "regex"}


def _split(output: str) -> tuple[list[str], bool]:
    """Content lines of an output, and whether it carried `read_file` line numbers.

    Prefixes are stripped only when every line is numbered 1, 2, 3, ... so that stripping
    can be undone exactly (a truncated `read_file` output is kept as raw lines).
    """
    lines = output.split("\n")
    for i, line in enumerate(lines, 1):
        m = _NUMBERED.match(line)
        if not m or int(m.group(1)) != i:
            return lines, False
    return [line[_NUMBERED.match(line).end() :] for line in lines], True  # type: ignore[union-attr]


def _join(lines: list[str], numbered: bool) -> str:
    if numbered:
        return "\n".join(f"{n}\t{line}" for n, line in enumerate(lines, 1))
    return "\n".join(lines)


@dataclasses.dataclass
class _Ref:
    label: str
    lines: list[str]
    numbered: bool
    shingles: frozenset[str]


class ContentReuser:
    """Folds tool outputs within one agent trajectory. Use one instance per trajectory."""

    def __init__(self, sim_threshold: float = 0.5, max_ratio: float = 0.7, min_lines: int = 12):
        self.sim_threshold = sim_threshold
        self.max_ratio = max_ratio
        self.min_lines = min_lines
        self.stats: dict = dict.fromkeys(
            ("outputs_seen", "folded", "exact_repeats", "chars_in", "chars_out"), 0
        )
        self.stats["seconds"] = 0.0
        self._index = LSHIndex(bands=32, rows=4)
        self._refs: list[_Ref] = []
        self._seen: dict[str, str] = {}  # content hash -> label of the full output

    def process(self, label: str, output: str) -> str:
        """Return what the model should see for `output`: itself, a fold, or a repeat note."""
        start = time.perf_counter()
        result = self._process(label.replace("\n", " "), output)
        self.stats["outputs_seen"] += 1
        self.stats["chars_in"] += len(output)
        self.stats["chars_out"] += len(result)
        self.stats["seconds"] += time.perf_counter() - start
        return result

    def _process(self, label: str, output: str) -> str:
        lines, numbered = _split(output)
        if len(lines) < self.min_lines or output.startswith(("ERROR", "BLOCKED")):
            return output
        digest = hashlib.blake2b("\n".join(lines).encode(), digest_size=16).hexdigest()
        if digest in self._seen:
            self.stats["exact_repeats"] += 1
            return f"[reuse] {label}: identical to {self._seen[digest]}, shown in full earlier."
        shing = shingles("\n".join(lines), mask_numbers=True)
        if not shing:  # nothing to compare on; an empty set would match any other
            return output
        sig = signature(shing)
        best: _Ref | None = None
        best_sim = self.sim_threshold
        for key, _ in self._index.query(sig):
            ref = self._refs[key]  # type: ignore[index]
            sim = jaccard(shing, ref.shingles)
            better = sim > best_sim or (best is None and sim == best_sim)
            if ref.numbered == numbered and better:
                best, best_sim = ref, sim
        if best is not None:
            fold = _fold(label, best, lines)
            if len(fold) <= self.max_ratio * len(output):
                self.stats["folded"] += 1
                return fold
        self._seen[digest] = label
        self._index.add(len(self._refs), sig)
        self._refs.append(_Ref(label, lines, numbered, shing))
        return output


def _fold(label: str, ref: _Ref, lines: list[str]) -> str:
    """Render `lines` as `ref` plus an exact line diff (raw text, never masked).

    A changed line is shown complete as `<n>\t<line>` (its number in this output) and
    replaces the reference line in the same place. The old text is not repeated: the model
    saw it in the reference, and repeating it would double every changed line. Lines with
    no counterpart are marked: `+ <n>` inserted here, `- <n>` removed from the reference
    (reference numbering, text kept, because a missing line can be the answer).
    """
    body: list[str] = []
    matcher = difflib.SequenceMatcher(None, ref.lines, lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        k = min(i2 - i1, j2 - j1)
        body.extend(f"{j + 1}\t{lines[j]}" for j in range(j1, j1 + k))
        body.extend(f"+ {j + 1}\t{lines[j]}" for j in range(j1 + k, j2))
        body.extend(f"- {i + 1}\t{ref.lines[i]}" for i in range(i1 + k, i2))
    head = (
        f"[reuse] {label} is {ref.label} (shown in full earlier) with exactly these lines changed:"
    )
    if any(line[:2] in ("+ ", "- ") for line in body):
        head += " (+ inserted here; - removed, numbered as in the reference)"
    tail = f"[reuse] all other lines are identical. {len(lines)} lines total."
    return "\n".join([head, *body, tail])


def reconstruct(reference: str, folded: str) -> str:
    """Rebuild the original output from its reference and its fold (inverse of a fold)."""
    ref_lines, numbered = _split(reference)
    body = folded.split("\n")
    total = int(re.search(r"(\d+) lines total\.$", body[-1]).group(1))  # type: ignore[union-attr]
    shown: dict[int, tuple[str, str]] = {}  # line number here -> (mark, text)
    removed: set[int] = set()  # reference line numbers
    for entry in body[1:-1]:
        m = _ENTRY.fullmatch(entry)
        if m is None:
            raise ValueError(f"not a fold line: {entry!r}")
        if m.group(1) == "- ":
            removed.add(int(m.group(2)))
        else:
            shown[int(m.group(2))] = (m.group(1) or "", m.group(3))
    # Reference lines that were not removed map in order onto the lines here that are
    # either unchanged or changed; inserted lines consume no reference line.
    kept = iter(line for n, line in enumerate(ref_lines, 1) if n not in removed)
    lines: list[str] = []
    for n in range(1, total + 1):
        mark, text = shown.get(n, ("", ""))
        if mark != "+ ":
            original = next(kept)
            text = text if n in shown else original
        lines.append(text)
    return _join(lines, numbered)


def _label(name: str, args: tuple, kwargs: dict[str, Any]) -> str:
    main = kwargs.get(_MAIN_ARG[name], args[0] if args else "")
    return f"{name} {main}"


def wrap_tools(tools: list, reuser: ContentReuser) -> list:
    """Return `tools` with `read_file`, `bash` and `grep` routed through `reuser`.

    Each wrapped tool is a copy (same `name` and `spec`) of the original dataclass, so this
    module needs no import of the harness. Other tools are returned unchanged.
    """

    def wrap(tool: Any) -> Any:
        original = tool.run

        def run(*args: Any, **kwargs: Any) -> Any:
            output = original(*args, **kwargs)
            if not isinstance(output, str):
                return output
            return reuser.process(_label(tool.name, args, kwargs), output)

        return dataclasses.replace(tool, run=run)

    return [wrap(t) if t.name in _MAIN_ARG else t for t in tools]
