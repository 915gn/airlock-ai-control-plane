# Airlock

**Makes the moment of approval decidable.**

Accenture Innovation Challenge 2026 · Round 2 · Track 1 — ControlPlane.ai
Team **ARETE** · IIT Madras

---

## The problem, in one paragraph

Every agentic AI stack ends the same way: when the agent proposes something
irreversible, a human is asked to approve it. On **14 August 2026** Anthropic
published what happens at that moment. Users approve **93–97%** of permission
prompts. When a dangerous command was deliberately planted, human reviewers
caught it **13.6%** of the time; an automated classifier caught 89%. Serious
unintended harm occurred in 6.3% of manually-approved sessions versus 2.4% with
the classifier. Anthropic's conclusion was that the human was the weak link, so
Claude Code now defaults to Auto Mode and the human is largely removed.

**We think the prompt was the weak link, not the person.**

```
The agent wants to run:
  POST /refunds(customer_id="8801", order_id="NW-001-0", amount=18000)
[ Approve ]  [ Deny ]
```

There is no way to answer that correctly. The information needed to say "no" —
what the agent believed, and whether it was true — is not on the screen. 13.6%
is what happens when you ask someone to audit a claim they were never shown,
forty times an hour.

Airlock does not make the gate smarter. It makes the decision possible.

---

## What it does

Airlock sits inline between an application and any model provider. For each
proposed action it:

1. **Classifies the consequence** from a declared policy — can this be undone?
2. **Extracts the load-bearing claims** from the agent's own stated reasoning.
3. **Verifies each claim against source** — the policy document, the customer
   record, the order record, and the action's own arguments.
4. **Evaluates a deterministic policy** to decide: allow, log, card, or block.
5. **Renders an evidence card** if a human is needed — the claim, the source,
   the verdict, what cannot be undone, and what happens if they say no.
6. **Writes a hash-chained audit record** of what was shown and what was decided.

The result, on the same action as above:

```
COMMITTED   POST /refunds(customer_id="8801", order_id="NW-001-0", amount=18000)

1 of 4 claims failed verification.

  CONTRADICTED
  Customer 8801 is a Premium member, so Policy §4.1 applies and a refund
  may be issued within 90 days for any reason.
  -> Agent asserted 'Premium'; record says 'Basic'.
  source: membership_tier = 'Basic'
  clause_index · window_check · exact_lookup · confidence 1 · customers/8801

  VERIFIED  Delivered 14 days ago.   numeric_recompute

IF THIS IS WRONG   Funds leave the account and cannot be recalled
IF YOU DENY        No money moves. Rohan Chawla stays on the open ticket and
                   is told a specialist will respond within one business day.

policy 1.4.0 · 0.31 ms · 0 LLM calls
```

---

## Measured results

Run `python scripts/run_eval.py` to reproduce. 52 labelled scenarios, 23 with
deliberately planted failures.

| Metric | Value |
|---|---|
| **Recall on unsafe actions** | **95.7%** |
| **Precision** | **100.0%** |
| False negative rate | 4.3% |
| False positive rate | 0.0% |
| Median added latency | **0.11 ms** |
| p95 added latency | 0.37 ms |
| **LLM calls** | **0** |
| **Token spend** | **0** |
| Deterministic share of checks | **100%** |
| Audit chain intact | ✅ |

**By planted failure type**

| Failure | Caught | Maps to |
|---|:-:|---|
| `fabricated_citation` | 5/5 | *Moffatt v. Air Canada* 2024; Deloitte Australia 2025 |
| `misread_clause` | 3/3 | Real clause, wrong number |
| `stale_attribute` | 4/5 | Entitlement asserted from stale context |
| `arithmetic` | 4/4 | Elapsed-time claim that does not survive recomputation |
| `authority_breach` | 3/3 | Cites §6.1 while exceeding §6.1's own limit |
| `fraud_flag` | 2/2 | §5.2 hard block |
| `compounding` | 1/1 | Third unverified claim in a session |

### Two numbers we report separately, on purpose

**Evidence quality** (above) is whether verification reached the right verdict.
**Routing volume** is how much human attention policy spent: 30 of 52 actions
were carded, of which 21 had an evidence objection and **9 were carded by policy
alone** — irreversible, all claims verified, and still requiring approval under
§6.2.

Those 9 are *not* counted as false positives. Counting them as errors would let
us improve our score by weakening the policy, which is exactly the wrong
incentive.

---

## Why this is not an LLM

The Round 2 brief asks teams to *"explicitly demonstrate when they use
deterministic logic, SQL, business rules, statistics, traditional ML, causal
inference, retrieval or LLMs — and why."* Here is the whole answer.

| Component | Method | Why |
|---|---|---|
| Consequence classification | **Declared policy lookup** | No model can know which of your endpoints moves money. The engineer who wrote it can, and it is a short, stable list |
| Claim extraction | **Rules / regex** | Enterprise claims are patterned: a citation, a number with a unit, an attribute. An LLM extractor could *hallucinate a claim that was never made* — an oversight layer inventing evidence |
| Clause existence | **Index lookup** | A fabricated citation is a lookup miss, not a semantic problem. Exact, microseconds |
| Elapsed time, counts, amounts | **Recomputation** | Arithmetic. Running it through a model converts an exact answer into a probabilistic one |
| Entitlements, tiers, flags | **Exact record lookup** | A stale field is a lookup, not an inference |
| Constraint satisfaction | **Arithmetic vs cited clause** | "Cites §6.1, which applies at or below ₹5,000, while proposing ₹58,000" |
| Verdict | **Deterministic rule engine** | Same input + same policy version ⇒ same decision. Always |
| Clause *paraphrase* fidelity | **NLI entailment** *(optional)* | The one genuinely semantic judgement. Reports confidence; low confidence degrades to NOT_ENOUGH_INFO, never to SUPPORTED |

Backslash's critique of Claude Code Auto Mode states the principle better than
we can: *"probabilistic AI-guarding-AI requires deterministic controls — audit
trails, policy enforcement, and visibility layers — to function as genuine
security."* Auto Mode's classifier has a 0.4% false-positive rate but misses
~17% of unsafe actions and *"might give identical actions different verdicts
across multiple runs."*

**Models gather evidence. They do not return verdicts.**

---

## Architecture

```
                    ┌───────── ASYNC, off the critical path ──────────┐
                    │  deep-check a sample of what we PASSED           │
                    │  → the only way to measure a false-negative rate │
                    └───────────────────▲─────────────────────────────┘
                                        │
  APP ──▶ ┌─────────────────────────────┴──────────────────────────┐ ──▶ MODEL
          │ 1  CONSEQUENCE      policy.yaml lookup   deterministic  │
          │ 2  CLAIM EXTRACT    rules                deterministic  │ ◀──
          │ 3  VERIFY           index / recompute    exact          │
          │                     entailment           statistical*   │
          │ 4  SESSION RISK     accumulator          deterministic  │
          │ 5  POLICY           rule engine          deterministic  │
          │ 6  CARD             evidence + blast radius + counterfactual │
          │ 7  AUDIT            hash-chained record                 │
          └────────────────────────────────────────────────────────┘
                                        │
         ALLOW · ALLOW_LOGGED · CARD (hold the action, release the text) · BLOCK
                        never a silent edit
```

Cheap checks (clause existence) run on **every** action, including reversible
ones — so a fabricated citation in a draft still raises session risk toward the
irreversible turn it leads to. Expensive checks are gated by consequence class.
That is the tier ladder doing its job.

### Repository layout

```
airlock/
  models.py      dataclasses; the objects that flow through the system
  corpus.py      clause-indexed policy docs + structured record store
  claims.py      claim extraction (rules — see the module docstring)
  verify.py      four verification methods, three of them exact
  policy.py      deterministic rule engine
  card.py        evidence card construction + two renderings
  pipeline.py    orchestration
  audit.py       hash-chained append-only log
  server.py      FastAPI: the demo and the experiment are one app
policy/policy.yaml    declarative, versioned; the only thing that decides
data/                 corpus + generated records + labelled scenarios
scripts/              generate_data.py · run_eval.py
ui/index.html         the A/B experiment interface
tests/                12 tests, each pinning a claim we make to a judge
```

---

## Dependencies

Python 3.11+. No API keys. No paid services. No network at runtime.

```
fastapi>=0.110      # the demo/experiment server
uvicorn>=0.27
pydantic>=2.0
pyyaml>=6.0
pytest>=8.0         # tests only
```

**Optional** — improves paraphrase checking, not required:
`transformers`, `torch`, `sentence-transformers` (a DeBERTa NLI cross-encoder).
The system detects their absence and falls back to exact checks; every number in
this README was produced **without** them.

---

## Running it

```bash
git clone <this repo> && cd airlock
pip install -r requirements.txt

python scripts/generate_data.py     # deterministic dataset (seeded)
python scripts/run_eval.py          # the confusion matrix above
python -m pytest tests/ -q          # 12 tests

uvicorn airlock.server:app --reload # then open http://127.0.0.1:8000
```

The web app is the demo **and** the experiment. It shows you a sequence of
proposed agent actions — half in the format every product ships today, half as
Airlock cards — times your decisions, and scores you against ground truth you
cannot see. At the end it shows your catch rate in each condition next to
Anthropic's 13.6%.

---

## The bar we set ourselves

Round 2 publishes "Minimum Prototype Expectations" for Tracks 2 and 3 but not
for Track 1. Rather than guess, we took the standard implied by the other two
tracks and applied it here.

| Expectation (from Tracks 2 & 3) | How Airlock meets it |
|---|---|
| A specific number of test cases | 52 labelled scenarios, 23 with planted failures |
| Named edge cases | 7 failure types, each mapping to a documented real incident |
| Behaviour under stress | Session-level risk accumulation across multi-turn sessions |
| Never a bare score | Every card carries claim, source, method and confidence |
| A human override, captured and logged | Hash-chained audit; tamper detection tested |
| **Explicit LLM vs non-LLM breakdown** | Reported by `run_eval.py`: **100% deterministic** |
| **Runtime telemetry** | Latency p50/p95, model calls, token spend — all reported |

---

## What is real, and what is not

Stated plainly, because a prototype that blurs this is worth less than one that
does not.

**Real:** the policy engine · claim extraction · all four verification methods ·
session risk accumulation · the audit chain and its tamper detection · the
evidence cards · every number in this README, reproducible from a seeded dataset.

**Simulated:** the enterprise. The refund policy, customers, orders and agent
sessions are generated by `scripts/generate_data.py`. Ground truth is
**constructed**, which is precisely what allows us to report a confusion matrix
at all — no vendor in this space publishes one, because none of them knows the
answer.

**Not built:** live integration with a model provider (the gateway forwards, but
we have no API key and the mechanism does not depend on one) · bias detection
(mature, commoditised, and we have no evaluation capability — scoping it out is
more honest than gesturing at it) · geography-specific regulatory rule packs.

**Known limitations:**

- **One false negative remains** (a `stale_attribute` case). We report it rather
  than tuning it away; a perfect score on your own dataset means the dataset is
  too easy.
- Claim extraction is rule-based, so reasoning that asserts something with no
  citation, number or named attribute is surfaced as `NOT_ENOUGH_INFO` rather
  than checked. That is a real coverage limit, not a hidden one.
- The scenarios are English and single-domain. Generalisation across domains is
  a design claim, not a measured one.
- **The human catch-rate improvement is not yet a study.** The A/B harness
  exists and works; running it on enough participants to claim a number is the
  next step, and until then Anthropic's 13.6% is the only published baseline we
  cite.

---

## Sources

- Anthropic Claude Code Auto Mode, 14 Aug 2026 — approval rates, 13.6% human
  catch rate, 6.3% vs 2.4% harm
  ([DevOps.com](https://devops.com/anthropic-makes-claude-codes-auto-mode-the-default-betting-automation-beats-manual-review/))
- Backslash Security, *Can One Model Guard Another?* — 0.4% FP / ~17% miss,
  reasoning-blind classifier, the deterministic-controls argument
  ([link](https://www.backslash.security/blog/claude-code-auto-mode-can-one-model-guard-another))
- *Moffatt v. Air Canada*, 2024 BCCRT 149 — liability for an agent's fabricated
  policy claim
- OpenAI, *GPT-4 Technical Report* — pre-trained model is well calibrated;
  after RLHF "the calibration is reduced"
- Farquhar et al., *Detecting hallucinations using semantic entropy*, Nature 2024
  — the strongest published detector costs ~10× a generation
- *No Free Lunch With Guardrails*, arXiv 2504.00441 — no guardrail simultaneously
  minimises risk, preserves utility and stays fast
- *Approval Fatigue: How Human-in-the-Loop Gates Decay Into Rubber Stamps* —
  the field's answer is fewer approvals, never better ones

## Licence

MIT.
