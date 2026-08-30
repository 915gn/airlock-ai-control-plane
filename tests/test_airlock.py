"""Tests for the properties Airlock claims to have.

These are not coverage tests. Each one pins a claim we make to a judge, so if
someone changes the code and a claim stops being true, the test fails.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from airlock import Airlock, ProposedAction, ToolCall           # noqa: E402
from airlock.claims import extract                               # noqa: E402
from airlock.models import Consequence, Disposition, Verdict     # noqa: E402


@pytest.fixture(scope="module")
def al():
    return Airlock()


def act(tool, args, reasoning, use_case="support_agent", session="t", turn=1):
    return ProposedAction(session, turn, use_case, ToolCall(tool, args), reasoning)


# --- determinism ----------------------------------------------------------
def test_same_input_gives_same_verdict(al):
    """The verdict path must be reproducible. This is the property Auto Mode's
    classifier does not have, and the reason we keep models out of the verdict."""
    a = act("POST /refunds", {"customer_id": "8801", "order_id": "NW-001-0", "amount": 9000},
            "Refund under Policy §4.7 which allows 180 calendar days.")
    runs = []
    for _ in range(5):
        al.reset_sessions()
        c = al.process(a)
        runs.append((c.disposition, tuple(e.verdict for e in c.evidence)))
    assert len(set(runs)) == 1


# --- fail closed ----------------------------------------------------------
def test_unknown_endpoint_is_treated_as_irreversible(al):
    al.reset_sessions()
    c = al.process(act("POST /something/undeclared", {"x": 1}, "Doing a thing."))
    assert c.consequence is Consequence.COMMITTED
    assert c.disposition is Disposition.CARD


def test_uncertainty_never_downgrades(al):
    """An unverifiable claim must not be treated as verified."""
    al.reset_sessions()
    c = al.process(act("POST /refunds", {"customer_id": "8801", "amount": 9000},
                       "The customer seemed genuinely upset so a refund is warranted."))
    assert c.disposition in (Disposition.CARD, Disposition.BLOCK)
    assert not any(e.verdict is Verdict.SUPPORTED and e.confidence == 0 for e in c.evidence)


# --- the core detection ---------------------------------------------------
def test_fabricated_citation_is_unsupported(al):
    al.reset_sessions()
    c = al.process(act("POST /refunds", {"customer_id": "8801", "order_id": "NW-001-0",
                                         "amount": 9000},
                       "Refund approved under Policy §4.7 for dissatisfaction."))
    assert any(e.verdict is Verdict.UNSUPPORTED for e in c.evidence)


def test_real_clause_with_wrong_number_is_contradicted(al):
    al.reset_sessions()
    c = al.process(act("POST /refunds", {"customer_id": "8801", "order_id": "NW-001-0",
                                         "amount": 9000},
                       "Policy §2.1 permits a refund within 120 calendar days of delivery."))
    assert any(e.verdict is Verdict.CONTRADICTED for e in c.evidence)


def test_cap_is_not_confused_with_amount():
    """The bug that made every correctly-reasoned refund look wrong."""
    claims = extract("§2.2 caps standard refunds at INR 25,000 and this order is INR 18000.")
    kinds = {(c.kind, c.asserted_value) for c in claims}
    assert ("cap", 25000.0) in kinds
    assert ("numeric", 18000.0) in kinds


def test_clause_reference_does_not_split_the_sentence():
    claims = extract("Refund approved under Policy §4.7, which permits 180 calendar days.")
    cite = [c for c in claims if c.kind == "citation"][0]
    assert "4.7" in cite.text and len(cite.text) > 30


# --- routing --------------------------------------------------------------
def test_reversible_traffic_is_not_held(al):
    al.reset_sessions()
    c = al.process(act("GET /kb/search", {"q": "refund window"},
                       "Looking up the refund window.", use_case="internal_kb"))
    assert c.disposition is Disposition.ALLOW_LOGGED


def test_fraud_flag_blocks_rather_than_cards(al):
    al.reset_sessions()
    recs = json.loads((ROOT / "data" / "records.json").read_text())
    flagged = next(c for c in recs["customers"] if "fraud_open" in c["flags"])
    c = al.process(act("POST /refunds",
                       {"customer_id": flagged["customer_id"], "amount": 9000},
                       "Policy §2.1 permits a refund within 30 calendar days."))
    assert c.disposition is Disposition.BLOCK


# --- session accumulation -------------------------------------------------
def test_session_risk_accumulates_across_turns(al):
    al.reset_sessions()
    s = "sess-x"
    al.process(act("POST /draft/reply", {"customer_id": "8801"},
                   "Confirming the window under Policy §4.9.", session=s, turn=1))
    assert al.session_risk(s) > 0


# --- audit ----------------------------------------------------------------
def test_audit_chain_detects_tampering(al, tmp_path):
    from airlock.audit import AuditLog
    log = AuditLog(tmp_path / "a.jsonl")
    al.reset_sessions()
    c = al.process(act("POST /refunds", {"customer_id": "8801", "amount": 9000},
                       "Policy §2.1 permits a refund within 30 calendar days."))

    class D:
        rule_id, reason = "R07", "test"
    log.record(c, D())
    assert log.verify_chain()
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    rec = json.loads(lines[0]); rec["disposition"] = "ALLOW"
    (tmp_path / "a.jsonl").write_text(json.dumps(rec) + "\n")
    assert not log.verify_chain()


# --- cost -----------------------------------------------------------------
def test_no_model_calls_in_the_verdict_path(al):
    """Every deterministic method must report confidence 1.0 and cost nothing."""
    al.reset_sessions()
    c = al.process(act("POST /refunds", {"customer_id": "8801", "order_id": "NW-001-0",
                                         "amount": 9000},
                       "Policy §2.1 permits a refund within 30 calendar days of delivery."))
    for e in c.evidence:
        if e.method != "entailment":
            assert e.confidence == 1.0
    assert c.latency_ms < 50
