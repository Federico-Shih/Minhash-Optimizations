"""Tests for assignment2.minhash: determinism, estimator accuracy and LSH recall."""

import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from assignment2 import minhash
from assignment2.minhash import LSHIndex, estimate, jaccard, shingles, signature, tokens

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / "assignment2" / "datasets" / "tickets" / "env" / "history.jsonl"


def _bodies() -> list[str]:
    with HISTORY.open() as fh:
        return [json.loads(line)["body"] for line in fh if line.strip()]


def test_constants() -> None:
    assert (minhash.NUM_HASHES, minhash.SHINGLE_SIZE, minhash.SEED) == (128, 3, 480)


def test_tokens_and_masking() -> None:
    assert tokens("Hello, World-42!") == ["hello", "world", "42"]
    masked = tokens("E-1211 at 10:42 commit 3fa9c1d v4.2.7 deadbeef", mask_numbers=True)
    assert masked == ["e", "0", "at", "0", "0", "commit", "0", "v0", "0", "0", "deadbeef"]


def test_short_and_empty_texts() -> None:
    assert shingles("") == frozenset()
    assert shingles("!!!") == frozenset()
    assert shingles("just two") == frozenset({"just two"})
    assert shingles("a b c d") == frozenset({"a b c", "b c d"})


def test_empty_signature_and_estimate() -> None:
    empty = signature(frozenset())
    assert empty == (2**61 - 1,) * 128
    assert estimate(empty, empty) == 1.0
    assert jaccard(frozenset(), frozenset()) == 1.0


def test_identical_sets_give_one() -> None:
    s = shingles(_bodies()[0])
    assert len(signature(s)) == 128
    assert estimate(signature(s), signature(set(s))) == 1.0
    assert jaccard(s, s) == 1.0


def test_determinism_across_processes() -> None:
    text = _bodies()[3]
    code = (
        "import json, sys\n"
        "from assignment2.minhash import shingles, signature\n"
        "print(json.dumps(signature(shingles(sys.stdin.read()))))\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": "12345"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        input=text,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert tuple(json.loads(result.stdout)) == signature(shingles(text))


def test_estimator_close_to_exact() -> None:
    bodies = _bodies()
    rng = random.Random(0)
    sets = [shingles(b) for b in bodies]
    sigs = [signature(s) for s in sets]
    for _ in range(200):
        i, j = rng.sample(range(len(bodies)), 2)
        assert abs(estimate(sigs[i], sigs[j]) - jaccard(sets[i], sets[j])) <= 0.12


def test_lsh_recall_on_history() -> None:
    sets = [shingles(b) for b in _bodies()]
    index = LSHIndex()
    for n, s in enumerate(sets):
        index.add(n, signature(s))
    pairs = [
        (i, j)
        for i, j in itertools.combinations(range(len(sets)), 2)
        if jaccard(sets[i], sets[j]) >= 0.3
    ]
    assert pairs, "history should contain near-duplicate pairs"
    found = sum(j in {k for k, _ in index.query(signature(sets[i]))} for i, j in pairs)
    assert found / len(pairs) >= 0.95


def test_lsh_query_orders_best_first() -> None:
    index = LSHIndex()
    base = "the quick brown fox jumps over the lazy dog near the river bank today"
    index.add("far", signature(shingles("completely different words about something else")))
    index.add("near", signature(shingles(base + " again")))
    index.add("same", signature(shingles(base)))
    results = index.query(signature(shingles(base)))
    assert results[0] == ("same", 1.0)
    assert [k for k, _ in results][:2] == ["same", "near"]
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_bad_band_shape_raises() -> None:
    with pytest.raises(ValueError):
        LSHIndex(bands=10, rows=10)
    assert LSHIndex(bands=32, rows=4).rows == 4
