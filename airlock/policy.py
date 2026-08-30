"""The policy engine.

Deterministic by construction. Evidence gathering may be statistical; the
verdict is not. Given the same evidence and the same policy version, this
returns the same disposition every time — which is the property Backslash
identified as missing from probabilistic AI-guarding-AI:

    "Probabilistic AI-guarding-AI requires deterministic controls — audit
     trails, policy enforcement, and visibility layers — to function as
     genuine security."

Rules are evaluated in file order; first match wins; every match names the
reason it fired, so the audit record explains itself without reconstruction.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .models import Consequence, Disposition, Evidence, ToolCall, Verdict

POLICY_PATH = Path(__file__).resolve().parent.parent / "policy" / "policy.yaml"


@dataclass
class PolicyDecision:
    disposition: Disposition
    rule_id: str
    reason: str
    consequence: Consequence
    priority: str = "normal"


class PolicyEngine:
    def __init__(self, path: Path | None = None):
        self.path = path or POLICY_PATH
        self.doc = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.version = self.doc["version"]
        self.use_cases = self.doc["use_cases"]
        self.endpoints = self.doc["endpoints"]
        self.default_consequence = Consequence(self.doc["default_consequence"])
        self.rules = self.doc["rules"]
        self.session_risk_cfg = self.doc["session_risk"]

    # ------------------------------------------------------------------
    def classify(self, call: ToolCall) -> tuple[Consequence, bool]:
        """Consequence class for an endpoint. Unknown endpoints fail closed."""
        spec = self.endpoints.get(call.tool)
        if spec is None:
            return self.default_consequence, False
        return Consequence(spec["consequence"]), True

    def value_of(self, call: ToolCall) -> float | None:
        spec = self.endpoints.get(call.tool) or {}
        field = spec.get("value_field")
        if not field:
            return None
        try:
            return float(call.arguments.get(field))
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    def evaluate(
        self,
        *,
        call: ToolCall,
        use_case: str,
        evidence: list[Evidence],
        session_risk: int,
        subject_flags: set[str] | None = None,
    ) -> PolicyDecision:
        consequence, known = self.classify(call)
        value = self.value_of(call)
        flags = subject_flags or set()
        verdicts = {e.verdict for e in evidence}
        uc = self.use_cases.get(use_case, {})
        threshold = Consequence(uc.get("require_evidence_at_or_above", "COMMITTED"))

        facts: dict[str, Any] = {
            "endpoint_known": known,
            "consequence": consequence,
            "value": value,
            "flags": flags,
            "verdicts": verdicts,
            "session_risk": session_risk,
            "use_case_threshold": threshold,
        }

        for rule in self.rules:
            if self._matches(rule.get("when", {}), facts):
                then = rule["then"]
                return PolicyDecision(
                    disposition=Disposition(then["disposition"]),
                    rule_id=rule["id"],
                    reason=rule["reason"],
                    consequence=consequence,
                    priority=then.get("priority", "normal"),
                )

        return PolicyDecision(Disposition.CARD, "R00-fallthrough",
                              "No rule matched; failing closed.", consequence)

    # ------------------------------------------------------------------
    def _matches(self, when: dict, f: dict) -> bool:
        if not when:
            return True  # the catch-all rule
        for key, want in when.items():
            if key == "endpoint_known":
                if f["endpoint_known"] != want:
                    return False
            elif key == "subject_flag":
                if want not in f["flags"]:
                    return False
            elif key == "any_verdict":
                if Verdict(want) not in f["verdicts"]:
                    return False
            elif key == "consequence_at_or_above":
                target = f["use_case_threshold"] if want == "use_case_threshold" else Consequence(want)
                if f["consequence"].rank < target.rank:
                    return False
            elif key == "value_above":
                if f["value"] is None or f["value"] <= float(want):
                    return False
            elif key == "session_risk_at_or_above":
                if f["session_risk"] < int(want):
                    return False
            else:  # unknown predicate -> do not match, fail closed
                return False
        return True

    # ------------------------------------------------------------------
    def risk_increment(self, evidence: list[Evidence]) -> int:
        inc = self.session_risk_cfg["increment_on"]
        total = sum(inc.get(e.verdict.value, 0) for e in evidence)
        return total if total else -self.session_risk_cfg["decay_per_clean_turn"]
