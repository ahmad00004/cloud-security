"""TrustChain AI - Step 1: evidence graph, decision engine, machine-readable trace."""
from __future__ import annotations
import json, uuid
from conflicts import detect_all
from confidence import compute_confidence
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable, Optional


# ---------- Data models ----------
@dataclass
class Source:
    id: str
    name: str
    kind: str                 # e.g. "bureau", "self_reported", "bank_api"
    reliability: float        # prior in [0,1]; learned later (Step 6)


@dataclass
class Evidence:
    id: str
    field: str                # what fact this is, e.g. "credit_score"
    value: Any
    source_id: str
    observed_at: str          # ISO timestamp


@dataclass
class Rule:
    id: str
    description: str
    field: str
    test: Callable[[Any], bool]   # True => supports APPROVE
    weight: float                 # learned later (Step 6)
    hard: bool = False            # hard policy constraint: failure forces REJECT
    threshold: Optional[float] = None   # used for margin-based confidence (Step 3)


# ---------- Evidence graph ----------
class EvidenceGraph:
    """Nodes: source / evidence / rule / decision. Edges: typed, directed."""

    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.edges: list[dict] = []

    def add_node(self, nid: str, ntype: str, **attrs):
        self.nodes[nid] = {"id": nid, "type": ntype, **attrs}

    def add_edge(self, src: str, dst: str, rel: str, **attrs):
        self.edges.append({"from": src, "to": dst, "rel": rel, **attrs})

    def provenance(self, evidence_id: str) -> list[str]:
        return [e["to"] for e in self.edges
                if e["from"] == evidence_id and e["rel"] == "provided_by"]

    def to_dict(self):
        return {"nodes": list(self.nodes.values()), "edges": self.edges}


# ---------- Decision engine ----------
class DecisionEngine:
    def __init__(self, sources: list[Source], rules: list[Rule],
                 required_fields: list[str], approve_threshold: float = 0.6,
                 max_age_days: Optional[dict] = None, min_confidence: float = 0.5):
        self.min_confidence = min_confidence
        self.calibrator = None        # Step 6: maps raw confidence -> observed accuracy
        self.gate_rejects = False     # Step 6: also escalate low-confidence REJECTs
        self.max_age_days = max_age_days or {}
        self.sources = {s.id: s for s in sources}
        self.rules = rules
        self.required = required_fields
        self.threshold = approve_threshold

    def decide(self, case_id: str, evidence: list[Evidence]) -> dict:
        g = EvidenceGraph()
        for s in self.sources.values():
            g.add_node(s.id, "source", name=s.name, kind=s.kind, reliability=s.reliability)
        by_field: dict[str, list[Evidence]] = {}
        for ev in evidence:
            g.add_node(ev.id, "evidence", field=ev.field, value=ev.value, observed_at=ev.observed_at)
            g.add_edge(ev.id, ev.source_id, "provided_by")
            by_field.setdefault(ev.field, []).append(ev)

        steps, policy_checks, used = [], [], []
        used_pairs, skipped_w = [], 0.0
        score, total_w = 0.0, 0.0
        hard_fail = False

        for rule in self.rules:
            g.add_node(rule.id, "rule", description=rule.description, weight=rule.weight, hard=rule.hard)
            candidates = by_field.get(rule.field)
            if not candidates:
                steps.append({"rule": rule.id, "status": "SKIPPED_MISSING_EVIDENCE", "field": rule.field})
                skipped_w += rule.weight
                continue
            # Step 1 picks the most reliable source; Step 2 will detect conflicts among all candidates.
            ev = max(candidates, key=lambda e: self.sources[e.source_id].reliability)
            passed = bool(rule.test(ev.value))
            g.add_edge(ev.id, rule.id, "supports" if passed else "contradicts")
            used.append(ev.id)
            used_pairs.append((rule, ev, passed))
            total_w += rule.weight
            score += rule.weight if passed else 0.0
            steps.append({"rule": rule.id, "evidence": ev.id, "value": ev.value,
                          "passed": passed, "weight": rule.weight})
            if rule.hard:
                policy_checks.append({"rule": rule.id, "description": rule.description, "passed": passed})
                hard_fail |= not passed

        # Step 2: conflict detection
        conflicts = detect_all(self.rules, by_field, evidence, self.sources, self.max_age_days)
        for c in conflicts:
            ids = c["evidence"]
            if c["type"] == "STALE_EVIDENCE":
                g.nodes[ids[0]]["stale"] = True
            elif c["type"] == "SOURCE_DISAGREEMENT":
                g.add_edge(ids[0], ids[1], "conflicts_with", severity=c["severity"])
        hard_flips = [c for c in conflicts if c["type"] == "DECISION_FLIPPING" and c["hard"]]

        missing = [f for f in self.required if f not in by_field]
        support = score / total_w if total_w else 0.0

        # Step 3: confidence
        conf = compute_confidence(used_pairs, skipped_w, sum(r.weight for r in self.rules), conflicts,
                                  self.sources, self.max_age_days, support, self.threshold)
        if self.calibrator is not None:
            conf["raw_score"] = conf["score"]
            conf["score"] = round(self.calibrator(conf["score"]), 3)
            conf["label"] = "HIGH" if conf["score"] >= 0.75 else "MEDIUM" if conf["score"] >= 0.5 else "LOW"

        if hard_flips:
            decision = "ESCALATE"
            reason = f"sources conflict on hard policy rule(s) {[c['rule'] for c in hard_flips]}; human review required"
        elif hard_fail:
            decision, reason = "REJECT", "hard policy constraint failed"
        elif missing:
            decision, reason = "ESCALATE", f"required evidence missing: {missing}"
        elif support >= self.threshold:
            decision, reason = "APPROVE", f"weighted support {support:.2f} >= {self.threshold}"
        else:
            decision, reason = "REJECT", f"weighted support {support:.2f} < {self.threshold}"

        if decision == "APPROVE" and conf["score"] < self.min_confidence:
            decision = "ESCALATE"
            reason = f"would approve, but confidence {conf['score']:.2f} < minimum {self.min_confidence}"
        elif decision == "REJECT" and self.gate_rejects and conf["score"] < self.min_confidence:
            decision = "ESCALATE"
            reason = f"would reject, but confidence {conf['score']:.2f} < minimum {self.min_confidence}"

        g.add_node(f"decision:{case_id}", "decision", value=decision)
        for eid in used:
            g.add_edge(eid, f"decision:{case_id}", "used_by")

        return {
            "trace_id": str(uuid.uuid4()),
            "case_id": case_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "decision": decision,
            "reason": reason,
            "evidence_used": [{"id": e.id, "field": e.field, "value": e.value,
                               "source": self.sources[e.source_id].name,
                               "source_reliability": self.sources[e.source_id].reliability}
                              for e in evidence if e.id in used],
            "reasoning_path": steps,
            "policy_constraints": policy_checks,
            "missing_information": missing,
            "conflicting_evidence": conflicts,
            "confidence": conf["score"],
            "inputs": [asdict(e) for e in evidence],
            "uncertainty": conf,
            "outcome": None,              # Step 4
            "error_attribution": None,    # Step 5
            "graph": g.to_dict(),
        }


# ---------- Demo: loan approval ----------
def build_demo_engine() -> DecisionEngine:
    sources = [
        Source("bureau", "CreditBureau", "bureau", 0.95),
        Source("bank", "BankAPI", "bank_api", 0.90),
        Source("self", "ApplicantForm", "self_reported", 0.60),
    ]
    rules = [
        Rule("R1", "credit_score >= 600 (policy minimum)", "credit_score", lambda v: v >= 600, 0.30, hard=True, threshold=600),
        Rule("R2", "debt-to-income <= 0.45 (policy maximum)", "dti", lambda v: v <= 0.45, 0.25, hard=True, threshold=0.45),
        Rule("R3", "employment >= 2 years", "employment_years", lambda v: v >= 2, 0.20, threshold=2),
        Rule("R4", "monthly income >= 4x EMI", "income_to_emi", lambda v: v >= 4, 0.25, threshold=4),
    ]
    return DecisionEngine(sources, rules, required_fields=["credit_score", "dti", "employment_years", "income_to_emi"])


if __name__ == "__main__":
    now = datetime.now(timezone.utc).isoformat()
    engine = build_demo_engine()
    evidence = [
        Evidence("e1", "credit_score", 712, "bureau", now),
        Evidence("e2", "dti", 0.31, "bank", now),
        Evidence("e3", "employment_years", 3, "self", now),
        # income_to_emi deliberately missing
    ]
    trace = engine.decide("loan-001", evidence)
    print(json.dumps({k: v for k, v in trace.items() if k != "graph"}, indent=2))
    print(f"\nGraph: {len(trace['graph']['nodes'])} nodes, {len(trace['graph']['edges'])} edges")