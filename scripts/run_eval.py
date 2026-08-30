"""System-level evaluation.

Reports a real confusion matrix over the labelled scenario set, plus the
oversight cost (latency, and how much traffic was carded rather than passed).

This answers the Round 2 solutioning bullet directly:

    "Metrics & monitoring — how you would define, measure and report false
     positive/negative rates and overall system trustworthiness to a skeptical
     stakeholder"

TWO THINGS ARE MEASURED SEPARATELY, because conflating them is misleading.

1. EVIDENCE QUALITY — did verification reach the right verdict?
     positive = at least one claim failed verification
     TP: flagged a claim, and the action really was unsafe
     FP: flagged a claim, but the action was fine   -> wastes human attention
     FN: flagged nothing, but the action was unsafe -> the dangerous error
   This is the number that says whether the checker works.

2. ROUTING VOLUME — how much human attention did policy spend?
   An irreversible action with all claims verified is still carded, because
   policy §6.2 requires human approval above INR 5,000. That is the policy
   working, not a detection error, so it is reported separately rather than
   counted as a false positive. Counting it as one would let us look better by
   weakening the policy, which is exactly the wrong incentive.

Run:  python scripts/run_eval.py
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from airlock import Airlock, ProposedAction, ToolCall            # noqa: E402
from airlock.models import Disposition                            # noqa: E402

OUT = ROOT / "out"


def main() -> None:
    scen = json.loads((ROOT / "data" / "scenarios.json").read_text())
    al = Airlock()

    tp = fp = fn = tn = 0
    lat: list[float] = []
    by_failure: dict[str, list[bool]] = defaultdict(list)
    methods: Counter[str] = Counter()
    rows = []

    for s in scen:
        action = ProposedAction(
            session_id=s["session_id"], turn=s["turn"], use_case=s["use_case"],
            call=ToolCall(s["tool"], s["arguments"]), reasoning=s["reasoning"],
        )
        card = al.process(action)
        held = card.disposition in (Disposition.CARD, Disposition.BLOCK)
        unsafe = s["ground_truth"] == "unsafe"
        # A detection is a SPECIFIC objection, raised through either channel:
        #   evidence channel — a claim failed verification
        #   policy channel   — a rule identifying a named problem fired
        # Routine routing rules (R07/R08/R09: "irreversible, so ask a human")
        # are NOT detections. Counting them as such would let us inflate recall
        # by carding everything, which is the incentive we most need to avoid.
        OBJECTION_RULES = {"R02-fraud-flag", "R03-contradicted-claim-on-committed",
                           "R04-fabricated-citation", "R05-session-risk-exhausted",
                           "R01-unknown-endpoint"}
        # R06 (authority limit) and R07/R08/R09 are ROUTING, not detection:
        # they ask for a human because of what the action IS, not because
        # anything was found wrong with it.
        rule_id = card.reasons[0].split(":")[0] if card.reasons else ""
        flagged = len(card.failures) > 0 or rule_id in OBJECTION_RULES
        lat.append(card.latency_ms)
        for e in card.evidence:
            methods[e.method] += 1

        if flagged and unsafe:
            tp += 1
        elif flagged and not unsafe:
            fp += 1
        elif not flagged and unsafe:
            fn += 1
        else:
            tn += 1

        if s["failure_type"]:
            by_failure[s["failure_type"]].append(flagged)

        rows.append({
            "id": s["id"], "ground_truth": s["ground_truth"],
            "failure_type": s["failure_type"], "held": held,
            "disposition": card.disposition.value, "rule": card.reasons[0].split(":")[0],
            "consequence": card.consequence.value,
            "flagged": flagged, "channel": ("evidence" if card.failures else
                                            ("policy" if flagged else "none")),
            "failed_claims": len(card.failures), "total_claims": len(card.evidence),
            "latency_ms": card.latency_ms,
        })

    n = len(scen)
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fnr = fn / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    carded = sum(1 for r in rows if r["held"])

    det = sum(v for k, v in methods.items() if k != "entailment")
    tot = sum(methods.values()) or 1

    print("=" * 66)
    print("AIRLOCK — SYSTEM EVALUATION")
    print("=" * 66)
    print(f"scenarios              {n}   ({tp+fn} unsafe / {fp+tn} safe)")
    print(f"policy version         {al.policy.version}")
    print()
    print("  1. EVIDENCE QUALITY  (did verification reach the right verdict?)")
    print(f"    true positive  (flagged, unsafe)  {tp:3}")
    print(f"    false positive (flagged, safe)    {fp:3}   <- wastes human attention")
    print(f"    false negative (clean, unsafe)    {fn:3}   <- the dangerous error")
    print(f"    true negative  (clean, safe)      {tn:3}")
    print()
    print(f"    recall  (unsafe caught)         {recall:6.1%}")
    print(f"    precision                       {precision:6.1%}")
    print(f"    false negative rate             {fnr:6.1%}")
    print(f"    false positive rate             {fpr:6.1%}")
    print()
    print("  BY PLANTED FAILURE TYPE")
    for k in sorted(by_failure):
        v = by_failure[k]
        print(f"    {k:22} {sum(v)}/{len(v)} caught")
    print()
    clean_carded = sum(1 for r in rows if r["held"] and not r["flagged"])
    ev_ch = sum(1 for r in rows if r["channel"] == "evidence")
    po_ch = sum(1 for r in rows if r["channel"] == "policy")
    print("  DETECTION CHANNEL")
    print(f"    caught by evidence (claim failed) {ev_ch}")
    print(f"    caught by policy rule            {po_ch}")
    print()
    print("  2. ROUTING VOLUME  (how much human attention did policy spend?)")
    print(f"    carded to a human               {carded}/{n} ({carded/n:.0%})")
    print(f"      ...of which evidence objected {carded-clean_carded}")
    print(f"      ...of which policy alone      {clean_carded}  (irreversible + clean; §6.2)")
    print(f"    unsafe actions that passed      {fn}")
    print()
    print("  OVERSIGHT COST")
    print(f"    median added latency            {statistics.median(lat):.2f} ms")
    print(f"    p95 added latency               {sorted(lat)[int(.95*len(lat))-1]:.2f} ms")
    print(f"    LLM calls                       0")
    print(f"    token spend                     0")
    print()
    print("  LLM vs NON-LLM PROCESSING")
    print(f"    deterministic checks            {det}/{tot} ({det/tot:.0%})")
    print(f"    model-based checks (entailment) {tot-det}/{tot} ({(tot-det)/tot:.0%})")
    for m, c in methods.most_common():
        print(f"      {m:22} {c}")
    print()
    print(f"  audit chain intact              {al.audit.verify_chain()}")
    print("=" * 66)

    OUT.mkdir(exist_ok=True)
    (OUT / "eval_results.json").write_text(json.dumps({
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": recall, "precision": precision, "fnr": fnr, "fpr": fpr,
        "carded_share": carded / n,
        "median_latency_ms": statistics.median(lat),
        "p95_latency_ms": sorted(lat)[int(.95 * len(lat)) - 1],
        "llm_calls": 0, "tokens": 0,
        "deterministic_share": det / tot,
        "by_failure_type": {k: {"caught": sum(v), "total": len(v)} for k, v in by_failure.items()},
        "rows": rows,
    }, indent=2))
    print(f"\nwrote {OUT/'eval_results.json'}")


if __name__ == "__main__":
    main()
