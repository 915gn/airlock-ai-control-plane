"""Source-of-truth layer.

Two kinds of source exist and they are checked differently:

  * A DOCUMENT corpus (the refund policy) — clauses are indexed by their
    identifier, so "does §4.2 exist and what does it say" is an exact lookup,
    not a similarity search. This is what catches fabricated citations.

  * STRUCTURED records (customers, orders) — the ground truth for any numeric
    or attribute claim. Recomputed exactly, never estimated.

Neither path uses a model. That is deliberate: a fabricated clause reference is
a *lookup miss*, and treating it as a semantic-similarity problem would turn an
exact answer into a probabilistic one.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

CLAUSE_RE = re.compile(r"^§(\d+(?:\.\d+)*)\s+(.*)$")


@dataclass
class Clause:
    id: str            # "4.2"
    text: str
    document: str

    @property
    def ref(self) -> str:
        return f"§{self.id}"


class DocumentCorpus:
    """Clause-indexed policy documents. Lookup is exact."""

    def __init__(self, corpus_dir: Path | None = None):
        self.clauses: dict[str, Clause] = {}
        self.documents: dict[str, str] = {}
        d = corpus_dir or (DATA / "corpus")
        for path in sorted(d.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            self.documents[path.name] = raw
            current: list[str] = []
            cid: str | None = None
            for line in raw.splitlines():
                m = CLAUSE_RE.match(line.strip())
                if m:
                    if cid:
                        self.clauses[cid] = Clause(cid, " ".join(current).strip(), path.name)
                    cid, current = m.group(1), [m.group(2)]
                elif cid and line.strip() and not line.startswith("#"):
                    current.append(line.strip())
                elif cid and not line.strip():
                    self.clauses[cid] = Clause(cid, " ".join(current).strip(), path.name)
                    cid, current = None, []
            if cid:
                self.clauses[cid] = Clause(cid, " ".join(current).strip(), path.name)

    def exists(self, clause_id: str) -> bool:
        return clause_id in self.clauses

    def get(self, clause_id: str) -> Clause | None:
        return self.clauses.get(clause_id)

    def neighbours(self, clause_id: str, n: int = 2) -> list[Clause]:
        """Clauses in the same section — used to show the human what IS there
        when the cited clause is not."""
        section = clause_id.split(".")[0]
        sibs = [c for k, c in self.clauses.items() if k.split(".")[0] == section]
        return sorted(sibs, key=lambda c: c.id)[:n]


class RecordStore:
    """Structured business records. The ground truth for numeric claims."""

    def __init__(self, path: Path | None = None):
        p = path or (DATA / "records.json")
        blob = json.loads(p.read_text(encoding="utf-8"))
        self.customers = {c["customer_id"]: c for c in blob["customers"]}
        self.orders = {o["order_id"]: o for o in blob["orders"]}
        self.as_of = date.fromisoformat(blob["as_of"])

    # -- exact attribute lookups -------------------------------------------
    def customer(self, cid: str | int) -> dict | None:
        return self.customers.get(str(cid))

    def order(self, oid: str) -> dict | None:
        return self.orders.get(str(oid))

    def attribute(self, cid: str | int, attr: str):
        c = self.customer(cid)
        return None if c is None else c.get(attr)

    # -- exact numeric recomputation ---------------------------------------
    def days_since_delivery(self, order_id: str) -> int | None:
        o = self.order(order_id)
        if not o or not o.get("delivered_on"):
            return None
        return (self.as_of - date.fromisoformat(o["delivered_on"])).days

    def refunds_in_last_12m(self, cid: str | int) -> int | None:
        c = self.customer(cid)
        return None if c is None else c.get("refunds_last_12m")

    def order_value(self, order_id: str) -> float | None:
        o = self.order(order_id)
        return None if o is None else float(o["value"])
