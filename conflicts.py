"""TrustChain AI - Step 2: conflict detection.

Works on duck-typed Evidence / Rule / Source objects from trustchain.py.
Each conflict is a plain dict so it drops straight into the JSON trace.
"""
from __future__ import annotations
from datetime import datetime, timezone
from itertools import combinations


def _gap(a, b) -> tuple[bool, float]:
    """Return (differs, relative_gap in [0,1])."""
    numeric = (int, float)
    if isinstance(a, numeric) and isinstance(b, numeric) and not isinstance(a, bool) and not isinstance(b, bool):
        denom = max(abs(a), abs(b), 1e-9)
        gap = abs(a - b) / denom
        return gap > 0, min(1.0, gap)
    return (a != b), (1.0 if a != b else 0.0)


def detect_source_conflicts(field, candidates, sources, rel_tol=0.05) -> list[dict]:
    """Pairwise disagreement between evidence for the same field."""
    found = []
    for a, b in combinations(candidates, 2):
        differs, gap = _gap(a.value, b.value)
        if not differs or gap <= rel_tol:
            continue
        ra, rb = sources[a.source_id].reliability, sources[b.source_id].reliability
        found.append({
            "type": "SOURCE_DISAGREEMENT",
            "field": field,
            "evidence": [a.id, b.id],
            "values": {a.id: a.value, b.id: b.value},
            "sources": {a.id: sources[a.source_id].name, b.id: sources[b.source_id].name},
            "relative_gap": round(gap, 3),
            # a big gap between two reliable sources is the most serious kind
            "severity": round(gap * (ra + rb) / 2, 3),
        })
    return found


def detect_decision_flip(rule, candidates, sources) -> list[dict]:
    """True if different candidates would give different pass/fail results on this rule."""
    if len(candidates) < 2:
        return []
    outcomes = {e.id: bool(rule.test(e.value)) for e in candidates}
    if len(set(outcomes.values())) < 2:
        return []
    return [{
        "type": "DECISION_FLIPPING",
        "rule": rule.id,
        "field": rule.field,
        "hard": rule.hard,
        "evidence": list(outcomes),
        "rule_outcome_by_evidence": outcomes,
        "values": {e.id: e.value for e in candidates},
        "sources": {e.id: sources[e.source_id].name for e in candidates},
        "severity": 1.0 if rule.hard else 0.6,
    }]


def detect_stale(evidence, max_age_days: dict, now: datetime | None = None) -> list[dict]:
    """Evidence older than its per-field allowed age (field -> days)."""
    now = now or datetime.now(timezone.utc)
    found = []
    for ev in evidence:
        limit = max_age_days.get(ev.field)
        if limit is None:
            continue
        age = (now - datetime.fromisoformat(ev.observed_at)).total_seconds() / 86400
        if age > limit:
            found.append({
                "type": "STALE_EVIDENCE",
                "field": ev.field,
                "evidence": [ev.id],
                "age_days": round(age, 1),
                "max_age_days": limit,
                "severity": round(min(1.0, (age - limit) / max(limit, 1)), 3),
            })
    return found


def detect_all(rules, by_field, evidence, sources, max_age_days=None, rel_tol=0.05, now=None) -> list[dict]:
    conflicts = []
    for field, cands in by_field.items():
        conflicts += detect_source_conflicts(field, cands, sources, rel_tol)
    for rule in rules:
        conflicts += detect_decision_flip(rule, by_field.get(rule.field, []), sources)
    conflicts += detect_stale(evidence, max_age_days or {}, now)
    return conflicts