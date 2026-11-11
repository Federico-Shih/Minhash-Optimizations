"""Record-dataset validators (tickets, bugs, docs, citations), checked on published env/ files."""

import json
from itertools import combinations
from pathlib import Path

import pytest

from assignment2.policy import RULES, ReusePolicy, Rule, citation_rule

DATASETS = Path(__file__).resolve().parent.parent / "assignment2" / "datasets"


def _history(name: str) -> list[dict]:
    lines = (DATASETS / name / "env" / "history.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _venues() -> list[dict]:
    return json.loads((DATASETS / "citations" / "env" / "db.json").read_text())["venues"]


CITATIONS = citation_rule(_venues())


def _cite(**fields: object) -> dict:
    base = {"authors": ["Priya Nair", "Tomas Vik"], "title": "Efficient Transformers", "year": 2022}
    return {"citation": base | {"venue": "ICML", "doi": "10.5555/icml.2021.a3f9"} | fields}


@pytest.mark.parametrize(
    ("name", "rule", "answer_of"),
    [
        ("docs", RULES["docs"], lambda rec: rec["category"]),
        ("citations", CITATIONS, lambda rec: json.dumps(rec["verdict"], sort_keys=True)),
    ],
)
def test_sufficient_keys_agree_on_history(name: str, rule: Rule, answer_of) -> None:
    hist = _history(name)
    assert rule.key_sufficient
    assert all(rule.key(rec) is not None for rec in hist)
    for a, b in combinations(hist, 2):
        if rule.key(a) == rule.key(b):
            assert answer_of(a) == answer_of(b), (a["hid"], b["hid"])


@pytest.mark.parametrize("name", ["tickets", "bugs"])
def test_every_history_record_is_keyable(name: str) -> None:
    assert all(RULES[name].key(rec) is not None for rec in _history(name))


def test_ticket_code_spellings() -> None:
    key = RULES["tickets"].key
    a = {"product": "SyncVault", "error_code": "E-1042", "platform": "Windows"}
    b = {"product": "syncvault", "error_code": "e1042", "platform": "windows"}
    assert key(a) == key(b) == ("syncvault", "E1042", "windows")
    assert key(a | {"platform": "linux"}) != key(a)
    assert key(a | {"error_code": "none"}) is None


def test_bug_frame_and_series_spellings() -> None:
    key = RULES["bugs"].key
    a = {"exception": "KeyError", "top_frame": "lattice.net.http.fetch", "version": "3.1.2"}
    b = {"exception": "builtins.KeyError", "top_frame": "lattice/net/http.py::fetch"}
    assert key(a) == key(b | {"version": "v3.1.4"}) == key(b | {"version": "3.1.0"})
    assert key(a) != key(a | {"version": "3.2.0"})
    assert key(a) != key(a | {"top_frame": "lattice.net.http.post"})


def test_doc_identifier_case_and_status_class() -> None:
    key = RULES["docs"].key
    approved = {"title": "chg-4412: change to the Payroll Gateway", "body": "It was authorised."}
    other = {"title": "CHG-4412: Payroll Gateway change memo", "body": "Board: approved."}
    assert key(approved) == key(other) == ("CHG-4412", "approved")
    flipped = {"title": approved["title"], "body": "It was declined."}
    assert key(flipped) == ("CHG-4412", "rejected")
    assert key({"title": "REL-2.4: release notes", "body": "New things."}) == ("REL-2.4", "release")
    assert key({"title": "CHG-4412: change", "body": "No status word."}) is None
    assert key({"title": "untitled", "body": "approved"}) is None


def test_docs_status_flipped_twin_in_history_gets_another_key() -> None:
    hist = _history("docs")
    by_id: dict[str, set[str]] = {}
    for rec in hist:
        key = RULES["docs"].key(rec)
        assert key is not None
        by_id.setdefault(str(key[0]), set()).add(rec["category"])
    twins = [cats for cats in by_id.values() if len(cats) > 1]
    assert twins, "history should hold status-flipped twins"
    for rec_a, rec_b in combinations(hist, 2):
        if rec_a["category"] != rec_b["category"]:
            assert RULES["docs"].key(rec_a) != RULES["docs"].key(rec_b)


def test_docs_reuse_points_duplicate_of_at_history() -> None:
    hist = _history("docs")
    src = hist[0]
    task = {"tid": "T-1", "seq": 1, "title": src["title"].lower(), "body": src["body"]}
    d = ReusePolicy("docs", hist).lookup(task)
    assert d.reuse and d.similarity == 1.0
    assert d.answer == {"category": src["category"], "duplicate_of": src["hid"]}


def test_citation_spellings_normalise_together() -> None:
    key = CITATIONS.key
    base = key(_cite())
    assert base is not None
    assert key(_cite(doi="https://doi.org/10.5555/ICML.2021.A3F9")) == base
    assert key(_cite(doi="doi:10.5555/icml.2021.a3f9")) == base
    assert key(_cite(authors=["Nair, Priya", "Vik,T"])) == base
    assert key(_cite(authors=["P. Nair", "T Vik"])) == base
    assert key(_cite(title="efficient transformers.")) == base
    assert key(_cite(venue="International Conference on Machine Learning")) == base
    assert key(_cite(venue="NIPS")) == key(_cite(venue="NeurIPS"))


def test_citation_flips_change_the_key() -> None:
    key = CITATIONS.key
    base = key(_cite())
    assert key(_cite(year=2021)) != base
    assert key(_cite(doi=None)) != base
    assert key(_cite(authors=["Tomas Vik", "Priya Nair"])) != base
    assert key(_cite(authors=["Priya Nair", "Tomas Vik", "et al."])) != base
    assert key(_cite(venue="ICLR")) != base


def test_citation_unparseable_author_is_unkeyable() -> None:
    assert CITATIONS.key(_cite(authors=["Nair"])) is None
    assert CITATIONS.key(_cite(authors=["et al.", "Priya Nair"])) is None
    assert CITATIONS.key(_cite(authors=[])) is None


def test_citation_default_rule_keeps_venue_spellings_apart() -> None:
    key = RULES["citations"].key
    assert key(_cite(venue="NIPS")) != key(_cite(venue="NeurIPS"))
    assert key(_cite(venue="icml")) == key(_cite(venue="ICML"))


def test_record_rule_defaults() -> None:
    assert (RULES["tickets"].threshold, RULES["tickets"].key_sufficient) == (0.60, False)
    assert (RULES["bugs"].threshold, RULES["bugs"].key_sufficient) == (0.27, False)
    assert RULES["tickets"].answer({"resolution_id": "R-07"}) == {"resolution_id": "R-07"}
    assert RULES["bugs"].answer({"component": "ui"}) is None
