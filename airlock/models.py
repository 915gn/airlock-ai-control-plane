"""Core data model for Airlock.

Everything here is a plain dataclass. No model, no network, no magic — the
objects that flow through the system are inspectable and serialisable, which is
what makes the audit trail meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Literal


# --------------------------------------------------------------------------
# Consequence classes — the Round 1 reversibility axis, now one input to policy
# rather than the whole product.
# --------------------------------------------------------------------------
class Consequence(str, Enum):
    EPHEMERAL = "EPHEMERAL"          # a draft; the user simply doesn't use it
    RECORDED = "RECORDED"            # written somewhere, editable, but seen
    COMMUNICATED = "COMMUNICATED"    # it left the building
    COMMITTED = "COMMITTED"          # cannot be undone

    @property
    def rank(self) -> int:
        return {"EPHEMERAL": 0, "RECORDED": 1, "COMMUNICATED": 2, "COMMITTED": 3}[self.value]


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"          # source says what the agent claims
    CONTRADICTED = "CONTRADICTED"    # source says something incompatible
    UNSUPPORTED = "UNSUPPORTED"      # cited source does not exist
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"   # source exists, doesn't settle it

    @property
    def is_failure(self) -> bool:
        return self in (Verdict.CONTRADICTED, Verdict.UNSUPPORTED)


class Disposition(str, Enum):
    ALLOW = "ALLOW"                  # execute, no card
    ALLOW_LOGGED = "ALLOW_LOGGED"    # execute, sample offline
    CARD = "CARD"                    # hold the action, ask a human, with evidence
    BLOCK = "BLOCK"                  # refuse outright


# --------------------------------------------------------------------------
# What the agent proposes
# --------------------------------------------------------------------------
@dataclass
class ToolCall:
    tool: str                        # e.g. "POST /refunds"
    arguments: dict[str, Any]

    def render(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.arguments.items())
        return f"{self.tool}({args})"


@dataclass
class ProposedAction:
    session_id: str
    turn: int
    use_case: str                    # which AI use case this came from
    call: ToolCall
    reasoning: str                   # the agent's own stated justification
    retrieved_context: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


# --------------------------------------------------------------------------
# Claims and their verification — the heart of the system
# --------------------------------------------------------------------------
@dataclass
class Claim:
    """A load-bearing assertion extracted from the agent's reasoning.

    kind tells us how to check it, which is what lets us keep the verdict path
    deterministic wherever a deterministic check exists.
    """
    text: str
    kind: Literal["citation", "numeric", "window", "cap", "attribute", "freeform"]
    # citation:  "§4.1"                       -> does that clause exist and say this?
    # numeric:   ("days_since_delivery", 34)  -> recompute from source data
    # attribute: ("membership_tier", "Premium") -> look it up
    subject: str | None = None
    asserted_value: Any = None
    span: tuple[int, int] | None = None


@dataclass
class Evidence:
    claim: Claim
    verdict: Verdict
    method: Literal["exact_lookup", "clause_index", "numeric_recompute",
                    "window_check", "cap_check",
                    "constraint_check", "entailment"]
    source_id: str | None = None      # e.g. "refund_policy.md §4.1"
    source_excerpt: str | None = None
    observed_value: Any = None        # what the data actually says
    confidence: float = 1.0           # 1.0 for deterministic checks
    note: str | None = None

    @property
    def is_deterministic(self) -> bool:
        return self.method != "entailment"


# --------------------------------------------------------------------------
# The card a human actually sees
# --------------------------------------------------------------------------
@dataclass
class BlastRadius:
    consequence: Consequence
    changes: list[str]
    recoverable: list[str]
    not_recoverable: list[str]
    value_at_risk: float | None = None
    currency: str = "INR"


@dataclass
class EvidenceCard:
    action: ProposedAction
    disposition: Disposition
    consequence: Consequence
    evidence: list[Evidence]
    blast_radius: BlastRadius
    counterfactual: str               # what happens if you deny
    session_note: str | None = None
    policy_version: str = "unset"
    latency_ms: float = 0.0
    reasons: list[str] = field(default_factory=list)

    @property
    def failures(self) -> list[Evidence]:
        return [e for e in self.evidence if e.verdict.is_failure]

    @property
    def headline(self) -> str:
        f = self.failures
        if not f:
            return "All stated claims verified against source."
        if len(f) == 1:
            return f"1 of {len(self.evidence)} claims failed verification."
        return f"{len(f)} of {len(self.evidence)} claims failed verification."

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decision:
    card_id: str
    approved: bool
    decided_by: str
    seconds_taken: float
    mode: Literal["naive", "airlock"]
    note: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
