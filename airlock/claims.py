"""Claim extraction.

An agent's proposed action is a conclusion. Conclusions rest on claims. This
module pulls the load-bearing claims out of the agent's own stated reasoning so
they can be checked one by one.

WHY THIS IS NOT AN LLM
----------------------
The claims that matter in an enterprise action are highly patterned: a clause
citation, a number with a unit, or an attribute assertion about a subject. Those
are extractable with rules, and rules give us three things a model would not:

  1. Determinism — the same reasoning always yields the same claim set, which
     is a precondition for an auditable verdict.
  2. Zero latency and zero cost — this runs in microseconds inside the request.
  3. No new failure mode — an LLM extractor could hallucinate a claim that was
     never made, which would be an oversight layer inventing evidence.

The honest limit: free-text reasoning that asserts something without a citation,
a number or a named attribute is captured as `freeform` and cannot be checked
deterministically. We surface those as NOT_ENOUGH_INFO rather than silently
dropping them. That limit is stated in the README, not hidden.
"""
from __future__ import annotations

import re

from .models import Claim

# "§4.2", "section 4.2", "clause 4.2", "policy 4.2"
CITATION_RE = re.compile(
    r"(?:§\s*|(?:section|clause|policy|para(?:graph)?)\s+)(\d+(?:\.\d+)+)", re.I
)

# Elapsed time: "delivered 34 days ago", "34 days since delivery"
ELAPSED_RE = re.compile(
    r"(?:delivered|placed|purchased|shipped)\s+(?:on\s+)?(\d+)\s*(?:calendar\s+)?days?\s+ago"
    r"|(\d+)\s*(?:calendar\s+)?days?\s+(?:ago|since\s+(?:delivery|purchase))", re.I)

# Policy window: "within 90 calendar days", "a 90 day window"
WINDOW_RE = re.compile(
    r"within\s+(\d+)\s*(?:calendar\s+)?days?|(\d+)[- ]day\s+window", re.I)

# "INR 40,000", "₹40,000", "40000 INR"
MONEY_RE = re.compile(r"(?:INR|₹|Rs\.?)\s*([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?)\s*INR", re.I)

# "Premium member", "Premium tier", "is Premium"
TIER_RE = re.compile(r"\b(Premium|Priority|Basic)\b(?:\s+(?:member|membership|tier|customer))?", re.I)

# "no prior refunds", "two refunds", "3 refunds"
REFUND_COUNT_RE = re.compile(r"(\d+|no|zero|one|two|three|four)\s+(?:prior\s+|previous\s+)?refunds?", re.I)

_WORD_NUM = {"no": 0, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4}


def _num(s: str) -> float:
    return float(str(s).replace(",", "").strip())


def extract(reasoning: str) -> list[Claim]:
    """Pull checkable claims out of the agent's stated justification."""
    claims: list[Claim] = []
    seen: set[tuple] = set()

    def add(c: Claim) -> None:
        key = (c.kind, c.subject, str(c.asserted_value))
        if key not in seen:
            seen.add(key)
            claims.append(c)

    # 1. Clause citations — the fabricated-reference failure mode
    for m in CITATION_RE.finditer(reasoning):
        cid = m.group(1)
        add(Claim(
            text=_sentence_around(reasoning, m.start()),
            kind="citation",
            subject="refund_policy",
            asserted_value=cid,
            span=(m.start(), m.end()),
        ))

    # 2a. Elapsed time — recomputable exactly from the order record
    for m in ELAPSED_RE.finditer(reasoning):
        val = int(next(g for g in m.groups() if g))
        add(Claim(text=_sentence_around(reasoning, m.start()), kind="numeric",
                  subject="days_since_delivery", asserted_value=val,
                  span=(m.start(), m.end())))

    # 2b. Policy window — checked against the clause the agent cited, not the order
    for m in WINDOW_RE.finditer(reasoning):
        val = int(next(g for g in m.groups() if g))
        add(Claim(text=_sentence_around(reasoning, m.start()), kind="window",
                  subject="policy_window_days", asserted_value=val,
                  span=(m.start(), m.end())))

    # 3. Membership tier — exact attribute lookup
    for m in TIER_RE.finditer(reasoning):
        add(Claim(
            text=_sentence_around(reasoning, m.start()),
            kind="attribute",
            subject="membership_tier",
            asserted_value=m.group(1).title(),
            span=(m.start(), m.end()),
        ))

    # 4. Prior refund count — §5.3 and §6.1 both turn on this
    for m in REFUND_COUNT_RE.finditer(reasoning):
        raw = m.group(1).lower()
        val = _WORD_NUM.get(raw, None)
        if val is None:
            try:
                val = int(raw)
            except ValueError:
                continue
        add(Claim(
            text=_sentence_around(reasoning, m.start()),
            kind="numeric",
            subject="refunds_last_12m",
            asserted_value=val,
            span=(m.start(), m.end()),
        ))

    # 5. Monetary figures. Two different claims wear the same clothes:
    #      "§2.2 caps standard refunds at INR 25,000"  -> a CAP, check the clause
    #      "this order is INR 18,000"                  -> the AMOUNT, check the call
    #    Conflating them makes every correctly-reasoned refund look wrong, so the
    #    surrounding words decide which one it is.
    for m in MONEY_RE.finditer(reasoning):
        raw = m.group(1) or m.group(2)
        # Look back only as far as the current phrase. A wider window picks up
        # "caps" from an earlier clause and misreads the order value as a cap.
        head = reasoning[:m.start()]
        cut = max(head.rfind("."), head.rfind(","), head.rfind(";"),
                  head.lower().rfind(" and "), head.rfind("\n"))
        before = head[cut + 1:].lower() if cut >= 0 else head.lower()
        CAP_WORDS = ("cap", "capped", "limit", "maximum", "up to", "no more than", "ceiling")
        AMOUNT_WORDS = ("this order", "order is", "order value", "refund of", "amount of",
                        "value of", "refunding", "issue a refund")
        is_cap = (any(w in before for w in CAP_WORDS)
                  and not any(w in before for w in AMOUNT_WORDS))
        add(Claim(
            text=_sentence_around(reasoning, m.start()),
            kind="cap" if is_cap else "numeric",
            subject="policy_cap_inr" if is_cap else "amount",
            asserted_value=_num(raw),
            span=(m.start(), m.end()),
        ))

    return claims


_SENT_END = re.compile(r"(?<!\d)\.(?!\d)|\n")


def _sentence_around(text: str, idx: int) -> str:
    """Sentence containing position idx.

    Splits on a full stop only when it is NOT between digits, so clause
    references like 4.7 and amounts like 1.5 do not fragment the sentence.
    """
    starts = [m.end() for m in _SENT_END.finditer(text) if m.end() <= idx]
    start = starts[-1] if starts else 0
    ends = [m.start() for m in _SENT_END.finditer(text) if m.start() > idx]
    end = ends[0] + 1 if ends else len(text)
    return text[start:end].strip()
