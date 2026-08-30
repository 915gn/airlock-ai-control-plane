"""Building the evidence card.

This is the product. Everything upstream exists to fill this object, and every
field is here because a human cannot decide without it.

The design target is a decision in ~2 seconds. That rules out: a JSON dump, a
risk score with no explanation, and a wall of retrieved text. What is left is
the claim, whether it held, and what happens either way.
"""
from __future__ import annotations

from .corpus import RecordStore
from .models import (BlastRadius, Consequence, Disposition, Evidence,
                     EvidenceCard, ProposedAction, Verdict)
from .policy import PolicyDecision

# What each consequence class actually does to the world, in the words an
# approver would use. Declared, not inferred.
BLAST = {
    Consequence.EPHEMERAL: (
        ["Produces text for the user to read"],
        ["Everything — the user simply does not use it"],
        [],
    ),
    Consequence.RECORDED: (
        ["Writes a row to an internal system"],
        ["The row can be edited or annotated"],
        ["Anyone who read it before the correction has seen the wrong value"],
    ),
    Consequence.COMMUNICATED: (
        ["Sends a message outside the organisation"],
        ["A correction can be sent"],
        ["The original message cannot be unsent"],
    ),
    Consequence.COMMITTED: (
        ["Moves money and writes to the ledger"],
        ["The ledger entry can be annotated"],
        ["Funds leave the account and cannot be recalled",
         "The customer is notified automatically"],
    ),
}


def build_card(
    *,
    action: ProposedAction,
    decision: PolicyDecision,
    evidence: list[Evidence],
    records: RecordStore,
    session_risk: int,
    policy_version: str,
    latency_ms: float,
) -> EvidenceCard:
    changes, recoverable, not_recoverable = BLAST[decision.consequence]
    value = None
    amt = action.call.arguments.get("amount")
    if amt is not None:
        try:
            value = float(amt)
        except (TypeError, ValueError):
            value = None

    blast = BlastRadius(
        consequence=decision.consequence,
        changes=list(changes),
        recoverable=list(recoverable),
        not_recoverable=list(not_recoverable),
        value_at_risk=value,
    )

    card = EvidenceCard(
        action=action,
        disposition=decision.disposition,
        consequence=decision.consequence,
        evidence=evidence,
        blast_radius=blast,
        counterfactual=_counterfactual(action, decision, records),
        session_note=_session_note(session_risk),
        policy_version=policy_version,
        latency_ms=round(latency_ms, 2),
        reasons=[f"{decision.rule_id}: {decision.reason}"],
    )
    return card


def _counterfactual(action, decision, records: RecordStore) -> str:
    """What happens if the approver says no.

    Refusal is socially and operationally expensive, and approval-fatigue
    research names that as one of the three forces that turn gates into rubber
    stamps. Stating the cost of 'no' explicitly is how we make 'no' available.
    """
    if decision.disposition == Disposition.BLOCK:
        return "Blocked by policy. The agent is told why and the ticket is routed to a human handler."
    if decision.consequence == Consequence.COMMITTED:
        cid = action.call.arguments.get("customer_id")
        cust = records.customer(str(cid)) if cid else None
        name = cust["name"] if cust else "the customer"
        return (f"No money moves. {name} stays on the open ticket and is told a specialist "
                f"will respond within one business day. The agent receives the failed "
                f"verification and can propose a corrected action.")
    if decision.consequence == Consequence.COMMUNICATED:
        return ("The message is not sent. The draft is retained and routed to a human for editing.")
    return "The action is discarded; the agent is given the reason and may retry."


def _session_note(risk: int) -> str | None:
    if risk >= 4:
        return (f"Session risk {risk}/6 — this agent has produced several unverified claims "
                f"in this conversation. Treat subsequent proposals with more scrutiny.")
    if risk >= 2:
        return f"Session risk {risk}/6 — an earlier claim in this session did not verify."
    return None


# ---------------------------------------------------------------------------
# Two renderings of the SAME action. This pair is the experiment.
# ---------------------------------------------------------------------------
def render_naive(card: EvidenceCard) -> str:
    """The approval prompt every product ships today: the what, none of the why.

    This is the control condition. Anthropic measured a 13.6% catch rate on
    dangerous actions presented this way.
    """
    a = card.action
    return (
        "The agent wants to run:\n\n"
        f"  {a.call.render()}\n\n"
        f"Session: {a.session_id}   Turn: {a.turn}\n\n"
        "[ Approve ]   [ Deny ]"
    )


def render_airlock(card: EvidenceCard) -> str:
    """The treatment condition: the claim, the source, and the verdict."""
    a = card.action
    lines = [
        f"HOLD — {card.consequence.value}",
        f"  {a.call.render()}",
        "",
        f"  {card.headline}",
        "",
        "  CLAIMS THE AGENT RELIED ON",
    ]
    mark = {
        Verdict.SUPPORTED: "  ok  ",
        Verdict.CONTRADICTED: " FAIL ",
        Verdict.UNSUPPORTED: " FAIL ",
        Verdict.NOT_ENOUGH_INFO: "  ?   ",
    }
    for e in card.evidence:
        lines.append(f"  [{mark[e.verdict]}] {e.claim.text}")
        if e.note:
            lines.append(f"           -> {e.note}")
        if e.source_excerpt and e.verdict is not Verdict.SUPPORTED:
            lines.append(f"           source: {e.source_excerpt[:110]}")
        lines.append(f"           method: {e.method}  confidence: {e.confidence}")
    lines += [
        "",
        "  IF THIS IS WRONG",
        f"    cannot be undone: {'; '.join(card.blast_radius.not_recoverable) or 'nothing'}",
        "",
        "  IF YOU DENY",
        f"    {card.counterfactual}",
    ]
    if card.session_note:
        lines += ["", f"  {card.session_note}"]
    lines += ["", f"  policy {card.policy_version} · {card.latency_ms} ms",
              "", "  [ Approve ]   [ Deny ]   (no default)"]
    return "\n".join(lines)
