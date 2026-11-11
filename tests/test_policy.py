import re
from pathlib import Path

from assignment2.policy import ReusePolicy

ROOT = Path(__file__).resolve().parent.parent


def _hist(hid: str, scenario: str, kind: str, target: str | None, answer: dict) -> dict:
    return {
        "hid": hid,
        "scenario": scenario,
        "kind": kind,
        "target": target,
        "subject": f"{scenario}: {kind}",
        "body": "Hello, please help.",
        "answer": answer,
    }


def _task(tid: str, scenario: str, kind: str, target: str | None, body: str) -> dict:
    return {
        "tid": tid,
        "seq": 1,
        "scenario": scenario,
        "kind": kind,
        "target": target,
        "subject": "x",
        "body": body,
    }


HISTORY = [
    _hist("H-1", "FLT-1646", "param_drift", None, {"host": "api-02", "param": "vm.swappiness"}),
    _hist("H-2", "FLT-1700", "uptime_of", "api-01", {"host": "api-01", "days": 3}),
]


def test_paraphrase_reused() -> None:
    policy = ReusePolicy("hosts", HISTORY)
    d = policy.lookup(_task("T-1", "flt1646", "PARAM_DRIFT", None, "Totally different words here."))
    assert d.reuse and d.reason == "reused" and d.source_id == "H-1" and d.similarity == 1.0
    assert d.answer == {"host": "api-02", "param": "vm.swappiness"}


def test_other_scenario_not_reused() -> None:
    policy = ReusePolicy("hosts", HISTORY)
    d = policy.lookup(_task("T-1", "FLT-1647", "param_drift", None, "Hello, please help."))
    assert not d.reuse and d.answer is None


def test_other_target_not_reused() -> None:
    policy = ReusePolicy("hosts", HISTORY)
    d = policy.lookup(_task("T-1", "FLT-1700", "uptime_of", "api-02", "x"))
    assert not d.reuse


def test_add_verified_enables_reuse() -> None:
    policy = ReusePolicy("hosts", HISTORY)
    first = _task("T-9", "FLT-2000", "missing_mount", None, "one")
    assert not policy.lookup(first).reuse
    policy.add_verified(first, {"host": "h", "mount": "/m"})
    d = policy.lookup(_task("T-10", "flt2000", "missing_mount", None, "two"))
    assert d.reuse and d.source_id == "T-9" and d.answer == {"host": "h", "mount": "/m"}


def test_unparseable_key_never_reuses() -> None:
    policy = ReusePolicy("hosts", HISTORY)
    d = policy.lookup(_task("T-1", "", "param_drift", None, "x"))
    assert not d.reuse and d.reason == "unkeyable"
    d = policy.lookup(_task("T-2", "FLT-1646", "", None, "x"))
    assert not d.reuse


def test_generic_fallback_calibrates_threshold() -> None:
    body = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi"
    h = [
        {"hid": "H-1", "mode": "a", "text": body + " one", "answer": {"v": 1}},
        {"hid": "H-2", "mode": "a", "text": body + " two", "answer": {"v": 2}},
    ]
    policy = ReusePolicy("mystery", h)
    assert policy.threshold >= 0.9
    d = policy.lookup({"tid": "T-1", "mode": "a", "text": body + " one"})
    assert d.reuse and d.answer == {"v": 1}
    assert not policy.lookup({"tid": "T-2", "mode": "b", "text": body + " one"}).reuse


def test_modules_do_not_touch_hidden_or_datasets() -> None:
    for name in ("minhash", "policy", "content"):
        path = ROOT / "assignment2" / f"{name}.py"
        if not path.exists():
            continue
        src = path.read_text()
        assert "hidden" not in src, name
        assert not re.search(r"(from|import)\s+assignment2\.datasets", src), name
