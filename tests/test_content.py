"""Tests for assignment2.content: lossless folds, savings, declines and tool wrapping."""

import difflib
import itertools
import random
import re
from pathlib import Path

import pytest
from spartacus.tools import core_tools

from assignment2.content import ContentReuser, reconstruct, wrap_tools

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "assignment2" / "datasets"


def _files(dataset: str) -> list[Path]:
    scenario = min((DATASETS / dataset / "env" / "scenarios").iterdir())
    return sorted(p for p in scenario.rglob("*") if p.is_file())


def _read_file(path: Path) -> str:
    """The `read_file` tool's rendering of a file."""
    return "\n".join(f"{n}\t{line}" for n, line in enumerate(path.read_text().splitlines(), 1))


def _label(path: Path) -> str:
    return f"read_file {path.parent.name}/{path.name}"


def _is_fold(text: str) -> bool:
    return text.startswith("[reuse]") and "lines total." in text


@pytest.mark.parametrize("dataset", ["hosts", "configs", "revisions"])
@pytest.mark.parametrize("numbered", [True, False])
def test_round_trip_every_ordered_pair(dataset: str, numbered: bool) -> None:
    render = _read_file if numbered else (lambda p: p.read_text())
    folds = 0
    for a, b in itertools.permutations(_files(dataset), 2):
        reuser = ContentReuser(max_ratio=10.0)
        reference, original = render(a), render(b)
        assert reuser.process(_label(a), reference) == reference
        out = reuser.process(_label(b), original)
        if _is_fold(out):
            folds += 1
            assert reconstruct(reference, out) == original
    assert folds >= 20


def test_round_trip_with_insertions_and_deletions() -> None:
    rng = random.Random(7)
    folds = 0
    base = [f"key_{i} = value {i}" for i in range(40)]
    for _ in range(200):
        lines = list(base)
        for _ in range(rng.randint(1, 6)):
            op, at = rng.choice("ird"), rng.randrange(len(lines))
            if op == "i":
                lines.insert(at, f"new {rng.random()}")
            elif op == "r":
                lines[at] = f"changed {rng.random()}"
            else:
                del lines[at]
        reuser = ContentReuser(sim_threshold=0.0, max_ratio=10.0)
        reference, original = "\n".join(base), "\n".join(lines)
        reuser.process("ref", reference)
        out = reuser.process("new", original)
        if _is_fold(out):
            folds += 1
            assert reconstruct(reference, out) == original
    assert folds >= 100


def test_hosts_fold_is_short() -> None:
    first, second = _files("hosts")[:2]
    reuser = ContentReuser()
    reuser.process(_label(first), _read_file(first))
    original = _read_file(second)
    out = reuser.process(_label(second), original)
    assert _is_fold(out)
    assert len(out) < 0.35 * len(original)
    assert reuser.stats["folded"] == 1


def test_logs_decline() -> None:
    first, second = _files("logs")[:2]
    reuser = ContentReuser()
    for path in (first, second):
        original = _read_file(path)
        assert reuser.process(_label(path), original) == original
    assert reuser.stats["folded"] == 0


def test_exact_repeat_is_one_line() -> None:
    path = _files("configs")[0]
    reuser = ContentReuser()
    reuser.process(_label(path), _read_file(path))
    out = reuser.process(f"bash cat {path.name}", path.read_text().rstrip("\n"))
    assert (
        out == f"[reuse] bash cat {path.name}: identical to {_label(path)}, shown in full earlier."
    )
    assert reuser.stats["exact_repeats"] == 1


def test_short_and_error_outputs_pass_through() -> None:
    reuser = ContentReuser()
    short = "\n".join(f"{n}\tline" for n in range(1, 5))
    error = "ERROR: " + "\n".join(["boom"] * 30)
    blocked = "BLOCKED: " + "\n".join(["no"] * 30)
    for text in (short, short, error, error, blocked):
        assert reuser.process("bash x", text) == text
    assert reuser.stats["outputs_seen"] == 5
    assert reuser.stats["chars_in"] == reuser.stats["chars_out"]


@pytest.mark.parametrize("dataset", ["hosts", "configs", "revisions"])
def test_changed_digits_are_visible(dataset: str) -> None:
    for a, b in itertools.permutations(_files(dataset), 2):
        reuser = ContentReuser()
        reuser.process(_label(a), _read_file(a))
        out = reuser.process(_label(b), _read_file(b))
        if not _is_fold(out):
            continue
        old, new = a.read_text().splitlines(), b.read_text().splitlines()
        matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
        for tag, _, _, j1, j2 in matcher.get_opcodes():
            if tag != "equal":
                for line in new[j1:j2]:
                    for digits in re.findall(r"\d+", line):
                        assert digits in out


def test_wrap_tools(tmp_path: Path) -> None:
    body = "\n".join(f"setting_{i} = {i}" for i in range(30))
    (tmp_path / "a.txt").write_text(body)
    (tmp_path / "b.txt").write_text(body.replace("setting_7 = 7", "setting_7 = 70"))
    tools = core_tools(str(tmp_path))
    reuser = ContentReuser()
    wrapped = wrap_tools(tools, reuser)
    assert [t.name for t in wrapped] == [t.name for t in tools]
    by_name = {t.name: t for t in wrapped}
    for name, tool in zip([t.name for t in tools], tools, strict=True):
        assert by_name[name].spec is tool.spec
        assert (by_name[name] is tool) == (name not in ("read_file", "bash", "grep"))
    read = by_name["read_file"].run
    assert read(path="a.txt").startswith("1\tsetting_0 = 0")
    out = read(path="b.txt")
    assert out.startswith("[reuse] read_file b.txt is read_file a.txt")
    assert "8\tsetting_7 = 70" in out
    assert by_name["bash"].run(command="cat a.txt").startswith("[reuse] bash cat a.txt: identical")
    assert reuser.stats["outputs_seen"] == 3
    assert reuser.stats["seconds"] > 0
