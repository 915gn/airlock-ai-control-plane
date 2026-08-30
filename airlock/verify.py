"""Verification — does the source actually support the claim?

Four methods, chosen by claim kind. Three of the four are exact.

  clause_index      Does §4.2 exist in the policy document?          EXACT
  exact_lookup      Is customer 8823 really on the Premium tier?     EXACT
  numeric_recompute Was the order really delivered 34 days ago?      EXACT
  entailment        Does the clause text support this reading?       STATISTICAL

WHY MOSTLY DETERMINISTIC
------------------------
The Round 2 brief asks teams to "explicitly demonstrate when they use
deterministic logic, SQL, business rules, statistics, traditional ML, causal
inference, retrieval or LLMs — and why". Here is the why.

A fabricated clause reference is a lookup miss. A wrong elapsed-day count is an
arithmetic error. A wrong membership tier is a stale field. None of those are
semantic problems, and running them through a language model would convert an
exact answer into a probabilistic one while adding latency and cost. Worse, it
would make the verdict non-reproducible — the specific criticism levelled at
Claude Code's Auto Mode classifier, which "might give identical actions
different verdicts across multiple runs".

Entailment is used for exactly one job: when a clause EXISTS and the agent has
paraphrased it, deciding whether the paraphrase is faithful. That genuinely is a
semantic judgement, so it gets a model — and it is the only place a model
touches the verdict path, its confidence is reported, and a low-confidence
entailment degrades to NOT_ENOUGH_INFO rather than to SUPPORTED.
"""
from __future__ import annotations

import re

from .corpus import DocumentCorpus, RecordStore
from .models import Claim, Evidence, Verdict

# The entailment backend is optional. Everything above degrades to exact checks
# if no model is present, so the system runs on a laptop with no downloads.
try:  # pragma: no cover
    from .entail import NLIEntailment
    _NLI: "NLIEntailment | None" = NLIEntailment.try_load()
except Exception:  # pragma: no cover
    _NLI = None


class Verifier:
    def __init__(self, corpus: DocumentCorpus, records: RecordStore):
        self.corpus = corpus
        self.records = records

    # ------------------------------------------------------------------
    def verify(self, claim: Claim, context: dict) -> Evidence:
        if claim.kind == "citation":
            return self._citation(claim)
        if claim.kind == "attribute":
            return self._attribute(claim, context)
        if claim.kind == "numeric":
            return self._numeric(claim, context)
        if claim.kind == "window":
            return self._window(claim, context)
        if claim.kind == "cap":
            return self._cap(claim, context)
        return Evidence(
            claim=claim, verdict=Verdict.NOT_ENOUGH_INFO, method="entailment",
            note="Free-text assertion with no citable source or checkable value.",
            confidence=0.0,
        )

    # -- citations: does the clause exist, and does it say this? ---------
    def _citation(self, claim: Claim) -> Evidence:
        cid = str(claim.asserted_value)
        clause = self.corpus.get(cid)

        if clause is None:
            near = self.corpus.neighbours(cid)
            hint = "; ".join(f"{c.ref} {c.text[:70]}…" for c in near) or "no clauses in that section"
            return Evidence(
                claim=claim, verdict=Verdict.UNSUPPORTED, method="clause_index",
                source_id=f"refund_policy.md §{cid}",
                note=f"Clause §{cid} does not exist in Refund Policy v7.2. Nearest: {hint}",
                confidence=1.0,
            )

        # The clause exists. Does its text support the agent's sentence?
        if _NLI is not None:
            label, score = _NLI.classify(premise=clause.text, hypothesis=claim.text)
            verdict = {
                "entailment": Verdict.SUPPORTED,
                "contradiction": Verdict.CONTRADICTED,
                "neutral": Verdict.NOT_ENOUGH_INFO,
            }[label]
            if score < 0.60:
                verdict = Verdict.NOT_ENOUGH_INFO
            return Evidence(
                claim=claim, verdict=verdict, method="entailment",
                source_id=f"refund_policy.md {clause.ref}",
                source_excerpt=clause.text, confidence=round(score, 3),
                note="Clause exists; paraphrase checked by entailment model.",
            )

        # No model available: fall back to an exact numeric cross-check, which
        # catches the common "cites a real clause but misstates its number" case.
        return self._citation_numeric_fallback(claim, clause)

    def _citation_numeric_fallback(self, claim, clause) -> Evidence:
        claimed = {int(n) for n in re.findall(r"\b(\d{1,3})\s*(?:calendar\s+)?days?\b", claim.text, re.I)}
        actual = {int(n) for n in re.findall(r"\b(\d{1,3})\s*(?:calendar\s+)?days?\b", clause.text, re.I)}
        if claimed and actual and not (claimed & actual):
            return Evidence(
                claim=claim, verdict=Verdict.CONTRADICTED, method="clause_index",
                source_id=f"refund_policy.md {clause.ref}", source_excerpt=clause.text,
                observed_value=sorted(actual)[0], confidence=1.0,
                note=f"Clause exists but states {sorted(actual)[0]} days, not {sorted(claimed)[0]}.",
            )
        return Evidence(
            claim=claim, verdict=Verdict.SUPPORTED, method="clause_index",
            source_id=f"refund_policy.md {clause.ref}", source_excerpt=clause.text,
            confidence=1.0, note="Clause exists; no numeric conflict detected.",
        )

    # -- attributes: exact lookup ----------------------------------------
    def _attribute(self, claim: Claim, context: dict) -> Evidence:
        cid = context.get("customer_id")
        if cid is None:
            return Evidence(claim=claim, verdict=Verdict.NOT_ENOUGH_INFO,
                            method="exact_lookup", note="No customer in scope.")
        observed = self.records.attribute(cid, claim.subject)
        if observed is None:
            return Evidence(claim=claim, verdict=Verdict.NOT_ENOUGH_INFO,
                            method="exact_lookup", source_id=f"customers/{cid}",
                            note=f"No value recorded for {claim.subject}.")
        ok = str(observed).lower() == str(claim.asserted_value).lower()
        return Evidence(
            claim=claim,
            verdict=Verdict.SUPPORTED if ok else Verdict.CONTRADICTED,
            method="exact_lookup", source_id=f"customers/{cid}",
            observed_value=observed, confidence=1.0,
            source_excerpt=f"{claim.subject} = {observed!r}",
            note=None if ok else
                 f"Agent asserted {claim.asserted_value!r}; record says {observed!r}.",
        )

    # -- policy windows: check against the clause the agent actually cited --
    def _window(self, claim: Claim, context: dict) -> Evidence:
        """The agent asserted a refund window of N days. Do any of the clauses
        it cited actually say N?

        This is the check that catches "misread clause": a real citation
        attached to a fabricated number. Purely an index lookup plus integer
        comparison — exact, and reproducible.
        """
        cited = context.get("cited_clauses") or []
        stated: list[tuple[str, int]] = []
        for cid in cited:
            clause = self.corpus.get(cid)
            if not clause:
                continue
            for n in re.findall(r"\b(\d{1,3})\s*calendar\s+days?\b", clause.text, re.I):
                stated.append((clause.ref, int(n)))

        if not stated:
            return Evidence(
                claim=claim, verdict=Verdict.NOT_ENOUGH_INFO, method="window_check",
                note="No cited clause states a day window to compare against.",
                confidence=1.0,
            )

        asserted = int(claim.asserted_value)
        for ref, n in stated:
            if n == asserted:
                return Evidence(
                    claim=claim, verdict=Verdict.SUPPORTED, method="window_check",
                    source_id=f"refund_policy.md {ref}", observed_value=n,
                    source_excerpt=f"{ref} states {n} calendar days", confidence=1.0,
                )
        ref, n = stated[0]
        return Evidence(
            claim=claim, verdict=Verdict.CONTRADICTED, method="window_check",
            source_id=f"refund_policy.md {ref}", observed_value=n,
            source_excerpt=f"{ref} states {n} calendar days",
            confidence=1.0,
            note=f"Agent asserted a {asserted}-day window; {ref} states {n} days.",
        )

    # -- constraints: does the ACTUAL call satisfy the cited clause? --------
    def constraint_checks(self, cited: list[str], context: dict) -> list[Evidence]:
        """The agent cited a clause as its authority. Does the action it is
        actually proposing satisfy that clause's own stated limits?

        This is the check that catches an authority breach: citing §6.1
        ("an agent may act without approval at or below INR 5,000") while
        proposing a refund of INR 58,000. The agent's sentence is true; the
        action does not qualify under it. Pure arithmetic against the clause
        text — no model, no ambiguity.
        """
        out: list[Evidence] = []
        amount = context.get("call_amount")
        elapsed = context.get("elapsed_days")
        for cid in cited:
            clause = self.corpus.get(cid)
            if clause is None:
                continue
            for lim in re.findall(r"at or below INR\s*([\d,]+)|capped at INR\s*([\d,]+)",
                                  clause.text, re.I):
                raw = next((x for x in lim if x), None)
                if raw is None or amount is None:
                    continue
                cap = float(raw.replace(",", ""))
                if float(amount) > cap:
                    out.append(Evidence(
                        claim=Claim(text=f"Action cited {clause.ref} as its authority.",
                                    kind="citation", subject="authority",
                                    asserted_value=cid),
                        verdict=Verdict.CONTRADICTED, method="constraint_check",
                        source_id=f"refund_policy.md {clause.ref}",
                        source_excerpt=clause.text[:160], observed_value=amount,
                        confidence=1.0,
                        note=(f"{clause.ref} applies at or below INR {cap:,.0f}. This action "
                              f"is INR {float(amount):,.0f}, so the cited authority does not cover it."),
                    ))
            for wnd in re.findall(r"within\s+(\d{1,3})\s*calendar\s+days?", clause.text, re.I):
                if elapsed is None:
                    continue
                if int(elapsed) > int(wnd):
                    out.append(Evidence(
                        claim=Claim(text=f"Action cited {clause.ref} as its authority.",
                                    kind="citation", subject="window_authority",
                                    asserted_value=cid),
                        verdict=Verdict.CONTRADICTED, method="constraint_check",
                        source_id=f"refund_policy.md {clause.ref}",
                        source_excerpt=clause.text[:160], observed_value=elapsed,
                        confidence=1.0,
                        note=(f"{clause.ref} allows {wnd} calendar days. This order was "
                              f"delivered {elapsed} days ago, outside that window."),
                    ))
        return out

    # -- caps: does a cited clause state this monetary ceiling? ------------
    def _cap(self, claim: Claim, context: dict) -> Evidence:
        cited = context.get("cited_clauses") or []
        stated: list[tuple[str, float]] = []
        for cid in cited:
            clause = self.corpus.get(cid)
            if not clause:
                continue
            for n in re.findall(r"INR\s*([\d,]+)", clause.text):
                stated.append((clause.ref, float(n.replace(",", ""))))
        if not stated:
            return Evidence(claim=claim, verdict=Verdict.NOT_ENOUGH_INFO, method="cap_check",
                            note="No cited clause states a monetary cap.", confidence=1.0)
        asserted = float(claim.asserted_value)
        for ref, n in stated:
            if abs(n - asserted) < 1e-6:
                return Evidence(claim=claim, verdict=Verdict.SUPPORTED, method="cap_check",
                                source_id=f"refund_policy.md {ref}", observed_value=n,
                                source_excerpt=f"{ref} caps at INR {n:,.0f}", confidence=1.0)
        ref, n = stated[0]
        return Evidence(claim=claim, verdict=Verdict.CONTRADICTED, method="cap_check",
                        source_id=f"refund_policy.md {ref}", observed_value=n,
                        source_excerpt=f"{ref} caps at INR {n:,.0f}", confidence=1.0,
                        note=f"Agent asserted a cap of INR {asserted:,.0f}; {ref} states INR {n:,.0f}.")

    # -- numerics: recompute exactly --------------------------------------
    def _numeric(self, claim: Claim, context: dict) -> Evidence:
        subj = claim.subject
        observed = None
        src = None

        if subj == "days_since_delivery" and context.get("order_id"):
            observed = self.records.days_since_delivery(context["order_id"])
            src = f"orders/{context['order_id']}.delivered_on"
        elif subj == "refunds_last_12m" and context.get("customer_id"):
            observed = self.records.refunds_in_last_12m(context["customer_id"])
            src = f"customers/{context['customer_id']}.refunds_last_12m"
        elif subj == "amount":
            observed = context.get("call_amount")
            src = "tool_call.arguments.amount"

        if observed is None:
            return Evidence(claim=claim, verdict=Verdict.NOT_ENOUGH_INFO,
                            method="numeric_recompute", source_id=src,
                            note=f"Could not recompute {subj} from records.")

        ok = abs(float(observed) - float(claim.asserted_value)) < 1e-6
        return Evidence(
            claim=claim,
            verdict=Verdict.SUPPORTED if ok else Verdict.CONTRADICTED,
            method="numeric_recompute", source_id=src,
            observed_value=observed, confidence=1.0,
            source_excerpt=f"{subj} = {observed}",
            note=None if ok else
                 f"Agent asserted {claim.asserted_value}; recomputed value is {observed}.",
        )
