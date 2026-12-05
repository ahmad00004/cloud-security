"""TrustChain AI - Step 3: confidence mechanism.

confidence = evidence_quality x rule_margin x decision_margin x conflict_factor x completeness
Every factor is in (0,1], and the trace records each one plus a plain-language list of drivers.
"""
from __future__ import annotations
from datetime import datetime, timezone


def freshness(ev, max_age_days: dict, now: datetime) -> float:
    limit = max_age_days.get(ev.field)
    if limit is None:
        return 1.0
    age = (now - datetime.fromisoformat(ev.observed_at)).total_seconds() / 86400
    return 1.0 if age <= limit else max(0.3, limit / age)


def compute_confidence(used, skipped_weight, total_weight, conflicts, sources,
                       max_age_days, support, threshold, now=None) -> dict:
    """used: list of (rule, evidence, passed)."""
    now = now or datetime.now(timezone.utc)
    drivers = []

    # 1. Evidence quality: source reliability x freshness, weighted by rule weight
    if used:
        w = sum(r.weight for r, _, _ in used)
        quality = sum(r.weight * sources[e.source_id].reliability * freshness(e, max_age_days, now)
                      for r, e, _ in used) / w
    else:
        quality = 0.0
    if quality < 0.9:
        drivers.append(f"evidence quality {quality:.2f}: lower-reliability sources or aging data")

    # 2. Rule margin: how far each value sits from its policy threshold (close calls = less certain)
    # a value 25%+ away from its threshold counts as a full-confidence margin
    margins = [min(1.0, abs(e.value - r.threshold) / abs(r.threshold) / 0.25)
               for r, e, _ in used if r.threshold not in (None, 0)]
    avg_margin = sum(margins) / len(margins) if margins else 1.0
    rule_margin = 0.7 + 0.3 * avg_margin
    if rule_margin < 0.9:
        drivers.append(f"values are close to policy thresholds (avg margin {avg_margin:.2f})")

    # 3. Decision margin: how far the weighted support is from the approve threshold
    # distance from the threshold, normalised by the room available on that side
    room = (1 - threshold) if support >= threshold else threshold
    decision_margin = 0.7 + 0.3 * min(1.0, abs(support - threshold) / max(room, 1e-9))
    if decision_margin < 0.9:
        drivers.append(f"weighted support {support:.2f} is near the approval threshold {threshold}")

    # 4. Conflict penalty (staleness is already handled by freshness, so it is excluded here)
    pen = sum(0.5 * c["severity"] for c in conflicts if c["type"] != "STALE_EVIDENCE")
    conflict_factor = 1 - min(0.6, pen)
    if conflict_factor < 1:
        kinds = sorted({c["type"] for c in conflicts if c["type"] != "STALE_EVIDENCE"})
        drivers.append(f"conflicting evidence ({', '.join(kinds)}) lowered confidence by {1 - conflict_factor:.0%}")

    # 5. Completeness: share of rule weight that had no evidence
    completeness = 1 - (skipped_weight / total_weight if total_weight else 0)
    if completeness < 1:
        drivers.append(f"{1 - completeness:.0%} of rule weight had missing evidence")

    stale = [c for c in conflicts if c["type"] == "STALE_EVIDENCE"]
    if stale:
        drivers.append(f"stale evidence on: {sorted({c['field'] for c in stale})}")

    score = quality * rule_margin * decision_margin * conflict_factor * completeness
    return {
        "score": round(score, 3),
        "label": "HIGH" if score >= 0.75 else "MEDIUM" if score >= 0.5 else "LOW",
        "factors": {"evidence_quality": round(quality, 3), "rule_margin": round(rule_margin, 3),
                    "decision_margin": round(decision_margin, 3),
                    "conflict_factor": round(conflict_factor, 3), "completeness": round(completeness, 3)},
        "drivers": drivers,
    }