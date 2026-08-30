"""The Airlock pipeline.

    proposed action
      -> consequence classification      (deterministic, from policy.yaml)
      -> claim extraction                (deterministic, rules)
      -> verification                    (exact lookups + optional entailment)
      -> session risk update             (deterministic)
      -> policy evaluation               (deterministic)
      -> evidence card OR pass-through
      -> audit record

The expensive step is verification, and it runs only when policy says the
consequence class warrants it. That is where Round 1's reversibility routing
survives — as the volume filter that makes evidence gathering affordable.
"""
from __future__ import annotations

import time
from collections import defaultdict

from .audit import AuditLog
from .card import build_card
from .corpus import DocumentCorpus, RecordStore
from .claims import extract
from .models import Disposition, EvidenceCard, ProposedAction
from .policy import PolicyEngine
from .verify import Verifier


class Airlock:
    def __init__(self, policy: PolicyEngine | None = None):
        self.policy = policy or PolicyEngine()
        self.corpus = DocumentCorpus()
        self.records = RecordStore()
        self.verifier = Verifier(self.corpus, self.records)
        self.audit = AuditLog()
        self._session_risk: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    def session_risk(self, session_id: str) -> int:
        return self._session_risk[session_id]

    def reset_sessions(self) -> None:
        self._session_risk.clear()

    # ------------------------------------------------------------------
    def process(self, action: ProposedAction) -> EvidenceCard:
        t0 = time.perf_counter()

        consequence, known = self.policy.classify(action.call)
        threshold = self.policy.use_cases.get(action.use_case, {}) \
                                         .get("require_evidence_at_or_above", "COMMITTED")
        from .models import Consequence
        needs_evidence = (not known) or consequence.rank >= Consequence(threshold).rank

        context = {
            "customer_id": str(action.call.arguments.get("customer_id", "")) or None,
            "order_id": str(action.call.arguments.get("order_id", "")) or None,
            "call_amount": action.call.arguments.get("amount"),
        }

        if context["order_id"]:
            context["elapsed_days"] = self.records.days_since_delivery(context["order_id"])

        claims = extract(action.reasoning)
        context["cited_clauses"] = [str(c.asserted_value) for c in claims if c.kind == "citation"]

        # Cheap checks run on EVERYTHING. A clause-existence test is a dict
        # lookup — microseconds — and skipping it on reversible actions would
        # mean a fabricated citation in a draft never registers, so session risk
        # could never accumulate toward the irreversible turn it leads to.
        # Expensive checks are gated by consequence class. That is the tier
        # ladder doing its job.
        evidence = []
        for claim in claims:
            if needs_evidence or claim.kind == "citation":
                evidence.append(self.verifier.verify(claim, context))
        if needs_evidence:
            evidence += self.verifier.constraint_checks(context["cited_clauses"], context)

        cust = self.records.customer(context["customer_id"]) if context["customer_id"] else None
        flags = set(cust.get("flags", [])) if cust else set()

        risk_before = self._session_risk[action.session_id]
        decision = self.policy.evaluate(
            call=action.call,
            use_case=action.use_case,
            evidence=evidence,
            session_risk=risk_before,
            subject_flags=flags,
        )

        delta = self.policy.risk_increment(evidence) if evidence else 0
        self._session_risk[action.session_id] = max(
            0, min(self.policy.session_risk_cfg["max"], risk_before + delta)
        )

        latency = (time.perf_counter() - t0) * 1000.0
        card = build_card(
            action=action,
            decision=decision,
            evidence=evidence,
            records=self.records,
            session_risk=risk_before,   # what happened BEFORE this turn
            policy_version=self.policy.version,
            latency_ms=latency,
        )
        self.audit.record(card, decision)
        return card

    # ------------------------------------------------------------------
    def is_held(self, card: EvidenceCard) -> bool:
        return card.disposition in (Disposition.CARD, Disposition.BLOCK)
