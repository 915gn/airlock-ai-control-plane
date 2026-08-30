"""Append-only audit log.

Every decision the system makes is recorded with the evidence that was shown to
the human, hash-chained so a record cannot be altered after the fact without
detection. This is the "deterministic control" half of the answer to
probabilistic guarding, and it is what makes an override defensible later.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "out"


class AuditLog:
    def __init__(self, path: Path | None = None):
        OUT.mkdir(exist_ok=True)
        self.path = path or (OUT / "audit.jsonl")
        self._prev = self._last_hash()

    def _last_hash(self) -> str:
        if not self.path.exists():
            return "0" * 64
        last = None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                last = line
        if not last:
            return "0" * 64
        return json.loads(last)["hash"]

    def record(self, card, decision) -> str:
        body = {
            "ts": datetime.utcnow().isoformat(),
            "session_id": card.action.session_id,
            "turn": card.action.turn,
            "use_case": card.action.use_case,
            "tool": card.action.call.tool,
            "arguments": card.action.call.arguments,
            "consequence": card.consequence.value,
            "disposition": card.disposition.value,
            "rule": decision.rule_id,
            "reason": decision.reason,
            "policy_version": card.policy_version,
            "latency_ms": card.latency_ms,
            "evidence": [
                {"claim": e.claim.text, "kind": e.claim.kind, "verdict": e.verdict.value,
                 "method": e.method, "source": e.source_id,
                 "observed": e.observed_value, "confidence": e.confidence}
                for e in card.evidence
            ],
            "prev": self._prev,
        }
        h = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
        body["hash"] = h
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(body, default=str) + "\n")
        self._prev = h
        return h

    def record_decision(self, decision) -> None:
        p = OUT / "decisions.jsonl"
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(decision), default=str) + "\n")

    def verify_chain(self) -> bool:
        """Recompute the chain; returns False if any record was altered."""
        prev = "0" * 64
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            claimed = rec.pop("hash")
            if rec["prev"] != prev:
                return False
            if hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest() != claimed:
                return False
            prev = claimed
        return True
