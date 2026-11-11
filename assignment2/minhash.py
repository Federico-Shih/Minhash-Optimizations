"""MinHash signatures and an LSH index, written from scratch on the standard library.

Why MinHash: deciding whether a new task (or tool result) repeats an earlier one needs a
similarity between texts. Exact Jaccard over shingle sets is the measure we trust, but
comparing every new text against every stored text is quadratic. A MinHash signature is a
fixed-length sketch whose components agree with probability equal to the Jaccard
similarity, and LSH banding turns those sketches into hash buckets so that only likely
matches are compared. Final reuse decisions still use exact `jaccard`; signatures and
LSH only pick the candidates.

Determinism: base hashes come from `hashlib.blake2b` (not Python's salted `hash`) and the
universal hash parameters from `random.Random(SEED)`, so signatures are identical across
processes and runs.
"""

import hashlib
import random
import re
from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence

NUM_HASHES = 128
SHINGLE_SIZE = 3
SEED = 480

_PRIME = 2**61 - 1  # Mersenne prime; also the "empty set" value of every component.
_rng = random.Random(SEED)
_PARAMS: tuple[tuple[int, int], ...] = tuple(
    (_rng.randrange(1, _PRIME), _rng.randrange(0, _PRIME)) for _ in range(NUM_HASHES)
)

_TOKEN = re.compile(r"[a-z0-9]+")
_DIGITS = re.compile(r"[0-9]+")
_HEX = re.compile(r"[0-9a-f]+")


def tokens(text: str, mask_numbers: bool = False) -> list[str]:
    """Lower-case alphanumeric runs.

    `mask_numbers=True` is the content-layer normalisation from the dataset READMEs: ids,
    timestamps and hashes change between otherwise identical tool outputs, so every digit
    run becomes `0`, and a hex-only token containing a digit (e.g. a commit hash) becomes `0`.
    """
    toks = _TOKEN.findall(text.lower())
    if not mask_numbers:
        return toks
    out: list[str] = []
    for tok in toks:
        if _HEX.fullmatch(tok) and _DIGITS.search(tok):
            out.append("0")
        else:
            out.append(_DIGITS.sub("0", tok))
    return out


def shingles(text: str, k: int = SHINGLE_SIZE, mask_numbers: bool = False) -> frozenset[str]:
    """Set of k-token shingles (word k-grams joined by spaces).

    A text with fewer than k tokens yields a single shingle of all its tokens, so short but
    non-empty texts never collapse to the empty set (which would look identical to any
    other empty text).
    """
    toks = tokens(text, mask_numbers)
    if not toks:
        return frozenset()
    if len(toks) < k:
        return frozenset([" ".join(toks)])
    return frozenset(" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1))


def _base_hash(shingle: str) -> int:
    return int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big")


def signature(shingle_set: Iterable[str]) -> tuple[int, ...]:
    """MinHash signature of length NUM_HASHES.

    Component i is min over the set of (a_i * x + b_i) mod p, with x the blake2b base hash.
    The empty set gives all components equal to p, so two empty sets estimate to 1.0.
    """
    sig = [_PRIME] * NUM_HASHES
    for shingle in shingle_set:
        x = _base_hash(shingle)
        sig = [min(m, (a * x + b) % _PRIME) for m, (a, b) in zip(sig, _PARAMS, strict=True)]
    return tuple(sig)


def estimate(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Estimated Jaccard: the fraction of equal signature components."""
    if len(sig_a) != len(sig_b):
        raise ValueError("signatures differ in length")
    if not sig_a:
        return 1.0
    return sum(x == y for x, y in zip(sig_a, sig_b, strict=True)) / len(sig_a)


def jaccard(set_a: frozenset[str] | set[str], set_b: frozenset[str] | set[str]) -> float:
    """Exact Jaccard similarity; used for final decisions. Two empty sets count as 1.0."""
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


class LSHIndex:
    """Banded LSH over MinHash signatures.

    The signature is cut into `bands` bands of `rows` components; two items become
    candidates when any band matches exactly. For true Jaccard s the probability of becoming
    a candidate is the S-curve

        P(s) = 1 - (1 - s**rows) ** bands

    The default 64 x 2 puts the curve low (P(0.2) ~ 0.93, P(0.3) ~ 0.998) because
    paraphrased duplicates in the datasets can sit at Jaccard 0.1-0.4. The cost is more false
    candidates, which is fine: callers confirm with exact `jaccard` and their own rules.
    """

    def __init__(self, bands: int = 64, rows: int = 2) -> None:
        if bands * rows != NUM_HASHES:
            raise ValueError(f"bands * rows must equal {NUM_HASHES}, got {bands} * {rows}")
        self.bands = bands
        self.rows = rows
        self._buckets: defaultdict[tuple[int, tuple[int, ...]], list[Hashable]] = defaultdict(list)
        self._sigs: dict[Hashable, tuple[int, ...]] = {}

    def _band_keys(self, sig: Sequence[int]) -> list[tuple[int, tuple[int, ...]]]:
        if len(sig) != NUM_HASHES:
            raise ValueError(f"signature must have length {NUM_HASHES}")
        r = self.rows
        return [(i, tuple(sig[i * r : (i + 1) * r])) for i in range(self.bands)]

    def add(self, key: Hashable, sig: Sequence[int]) -> None:
        """Index `sig` under `key`. Re-adding an existing key is ignored."""
        if key in self._sigs:
            return
        self._sigs[key] = tuple(sig)
        for band_key in self._band_keys(sig):
            self._buckets[band_key].append(key)

    def query(self, sig: Sequence[int]) -> list[tuple[Hashable, float]]:
        """Candidates sharing at least one band, with estimated Jaccard, best first.

        Ties keep insertion order, so results are deterministic.
        """
        found = {key for bk in self._band_keys(sig) for key in self._buckets.get(bk, ())}
        scored = [(key, estimate(sig, s)) for key, s in self._sigs.items() if key in found]
        scored.sort(key=lambda item: -item[1])  # stable sort keeps insertion order on ties
        return scored
