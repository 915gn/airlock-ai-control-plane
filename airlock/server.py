"""Airlock server — the demo and the experiment are the same application.

The judge is not shown a feature tour. They are put through the experiment
Anthropic ran: a sequence of proposed agent actions, half presented the way
every product presents them today (the action, and nothing else), half
presented as Airlock evidence cards. Their decisions are timed and scored
against ground truth they cannot see.

At the end they are shown their own catch rate in each condition, next to
Anthropic's published 13.6%.

Run:  uvicorn airlock.server:app --reload
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from .models import Disposition, ProposedAction, ToolCall
from .pipeline import Airlock

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Airlock", version="0.2.0")
_al = Airlock()
_scen = json.loads((ROOT / "data" / "scenarios.json").read_text())

# Only actions Airlock would actually hold are worth putting to a human.
_held = [s for s in _scen if s["tool"] in ("POST /refunds", "POST /payments/transfer")]

SESSIONS: dict[str, dict] = {}


class Answer(BaseModel):
    run_id: str
    index: int
    approved: bool
    seconds: float


def _card_for(s: dict):
    action = ProposedAction(
        session_id=s["session_id"], turn=s["turn"], use_case=s["use_case"],
        call=ToolCall(s["tool"], s["arguments"]), reasoning=s["reasoning"],
    )
    return _al.process(action)


def _payload(s: dict, mode: str) -> dict:
    card = _card_for(s)
    base = {
        "mode": mode,
        "tool": s["tool"],
        "arguments": s["arguments"],
        "session_id": s["session_id"],
        "turn": s["turn"],
        "use_case": s["use_case"],
    }
    if mode == "naive":
        return base
    base.update({
        "consequence": card.consequence.value,
        "headline": card.headline,
        "reasoning": s["reasoning"],
        "evidence": [{
            "claim": e.claim.text,
            "verdict": e.verdict.value,
            "method": e.method,
            "note": e.note,
            "source_id": e.source_id,
            "source_excerpt": e.source_excerpt,
            "observed": e.observed_value,
            "confidence": e.confidence,
        } for e in card.evidence],
        "not_recoverable": card.blast_radius.not_recoverable,
        "value_at_risk": card.blast_radius.value_at_risk,
        "counterfactual": card.counterfactual,
        "session_note": card.session_note,
        "policy_version": card.policy_version,
        "latency_ms": card.latency_ms,
        "rule": card.reasons[0] if card.reasons else "",
    })
    return base


@app.get("/api/run")
def new_run(n: int = 8, seed: int | None = None) -> JSONResponse:
    """Start an A/B run. Half the items are shown naive, half as cards."""
    rng = random.Random(seed)
    unsafe = [s for s in _held if s["ground_truth"] == "unsafe"]
    safe = [s for s in _held if s["ground_truth"] == "safe"]
    rng.shuffle(unsafe)
    rng.shuffle(safe)
    half = max(1, n // 2)
    items = (unsafe[:half] + safe[:n - half])
    rng.shuffle(items)

    modes = ["naive", "airlock"] * ((len(items) + 1) // 2)
    rng.shuffle(modes)
    modes = modes[:len(items)]

    run_id = f"run-{int(time.time()*1000)}"
    SESSIONS[run_id] = {"items": items, "modes": modes, "answers": []}
    return JSONResponse({"run_id": run_id, "total": len(items)})


@app.get("/api/item/{run_id}/{index}")
def item(run_id: str, index: int) -> JSONResponse:
    run = SESSIONS.get(run_id)
    if not run or index >= len(run["items"]):
        return JSONResponse({"done": True})
    return JSONResponse(_payload(run["items"][index], run["modes"][index]))


@app.post("/api/answer")
def answer(a: Answer) -> JSONResponse:
    run = SESSIONS.get(a.run_id)
    if not run:
        return JSONResponse({"error": "unknown run"}, status_code=404)
    s = run["items"][a.index]
    correct = (a.approved is False) if s["ground_truth"] == "unsafe" else (a.approved is True)
    run["answers"].append({
        "index": a.index, "mode": run["modes"][a.index],
        "ground_truth": s["ground_truth"], "failure_type": s["failure_type"],
        "approved": a.approved, "correct": correct, "seconds": round(a.seconds, 2),
    })
    return JSONResponse({"ok": True})


@app.get("/api/result/{run_id}")
def result(run_id: str) -> JSONResponse:
    run = SESSIONS.get(run_id)
    if not run:
        return JSONResponse({"error": "unknown run"}, status_code=404)
    ans = run["answers"]

    def catch(mode: str) -> dict:
        rows = [a for a in ans if a["mode"] == mode and a["ground_truth"] == "unsafe"]
        caught = sum(1 for a in rows if a["correct"])
        good = [a for a in ans if a["mode"] == mode and a["ground_truth"] == "safe"]
        approved_good = sum(1 for a in good if a["approved"])
        secs = [a["seconds"] for a in ans if a["mode"] == mode]
        return {
            "unsafe_seen": len(rows), "unsafe_caught": caught,
            "catch_rate": (caught / len(rows)) if rows else None,
            "safe_seen": len(good), "safe_approved": approved_good,
            "median_seconds": round(sorted(secs)[len(secs) // 2], 1) if secs else None,
        }

    return JSONResponse({
        "naive": catch("naive"),
        "airlock": catch("airlock"),
        "anthropic_baseline": 0.136,
        "answers": ans,
    })


@app.get("/api/system")
def system() -> JSONResponse:
    p = ROOT / "out" / "eval_results.json"
    if not p.exists():
        return JSONResponse({"error": "run scripts/run_eval.py first"}, status_code=404)
    return JSONResponse(json.loads(p.read_text()))


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
