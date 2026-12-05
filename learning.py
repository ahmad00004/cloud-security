"""TrustChain AI - Step 6: learning from outcomes.

Learns (1) rule weights, (2) source reliability, (3) a confidence calibrator, and reports
(4) policy-review recommendations. Hard policy rules are NEVER changed automatically.
"""
from __future__ import annotations
import json
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from feedback import evaluate, calibration_report


# ---------- replaying cases ----------
def with_outcome(trace: dict, actual: str) -> dict:
    predicted, correct, err = evaluate(trace["decision"], actual)
    trace["outcome"] = {"actual": actual, "predicted": predicted, "scored": correct is not None,
                        "correct": correct, "error_type": err}
    return trace


def replay_cases(engine, cases) -> list[dict]:
    """cases: list of {"case_id", "evidence", "actual"} -> traces with outcomes attached."""
    return [with_outcome(engine.decide(c["case_id"], c["evidence"]), c["actual"]) for c in cases]


# ---------- 1. confidence calibration ----------
class Calibrator:
    def __init__(self, xs, ys):
        self.xs, self.ys = list(xs), list(ys)

    def __call__(self, x: float) -> float:
        return float(np.clip(np.interp(x, self.xs, self.ys), 0.02, 0.98))

    def to_dict(self):
        return {"xs": self.xs, "ys": self.ys}


def fit_calibrator(traces, min_n: int = 100):
    scored = [t for t in traces if t["outcome"]["scored"]]
    if len(scored) < min_n:
        return None
    x = [t["confidence"] for t in scored]
    y = [1.0 if t["outcome"]["correct"] else 0.0 for t in scored]
    iso = IsotonicRegression(out_of_bounds="clip").fit(x, y)
    return Calibrator(iso.X_thresholds_, iso.y_thresholds_)


# ---------- 2. rule weights ----------
def learn_rule_weights(engine, traces, min_n: int = 100, blend: float = 0.5) -> dict:
    rows, y = [], []
    for t in traces:
        passed = {s["rule"]: s["passed"] for s in t["reasoning_path"] if "passed" in s}
        if all(r.id in passed for r in engine.rules):
            rows.append([1.0 if passed[r.id] else 0.0 for r in engine.rules])
            y.append(1 if t["outcome"]["actual"] == "REPAID" else 0)
    if len(rows) < min_n or len(set(y)) < 2:
        return {}
    coef = np.clip(LogisticRegression(C=1.0).fit(rows, y).coef_[0], 0.05, None)   # no negative weights
    learned = coef / coef.sum()
    return {r.id: round(float(blend * learned[i] + (1 - blend) * r.weight), 3) for i, r in enumerate(engine.rules)}


# ---------- 3. source reliability ----------
def learn_source_reliability(engine, traces, prior_strength: int = 10, min_n: int = 10, step: float = 0.5):
    """Where sources disagree enough to flip a rule, the source that agreed with the real outcome
    gains a little trust. Outcomes are noisy, so updates are relative (vs 50%) and shrunk by sample size."""
    by_name = {s.name: s.id for s in engine.sources.values()}
    counts: dict[str, list[int]] = {}
    for t in traces:
        for c in t["conflicting_evidence"]:
            if c["type"] != "DECISION_FLIPPING":
                continue
            for eid, passed in c["rule_outcome_by_evidence"].items():
                sid = by_name[c["sources"][eid]]
                implied = "REPAID" if passed else "DEFAULTED"
                k = counts.setdefault(sid, [0, 0])
                k[1] += 1
                k[0] += int(implied == t["outcome"]["actual"])
    new = {}
    for sid, (succ, n) in counts.items():
        if n < min_n:
            continue
        w = n / (n + prior_strength)
        prior = engine.sources[sid].reliability
        new[sid] = round(float(np.clip(prior + w * step * (succ / n - 0.5), 0.05, 0.99)), 3)
    return new, {sid: {"agreed_with_outcome": k[0], "conflicts": k[1]} for sid, k in counts.items()}


# ---------- 4. policy review (report only) ----------
def policy_review(engine, traces, min_n: int = 20) -> list[dict]:
    overall = float(np.mean([t["outcome"]["actual"] == "REPAID" for t in traces]))
    out = []
    for r in engine.rules:
        if not r.hard:
            continue
        failed = [t for t in traces
                  if any(s["rule"] == r.id and s.get("passed") is False for s in t["reasoning_path"])]
        if len(failed) < min_n:
            continue
        rate = float(np.mean([t["outcome"]["actual"] == "REPAID" for t in failed]))
        out.append({"rule": r.id, "description": r.description, "applicants_failing": len(failed),
                    "repay_rate_when_failed": round(rate, 3), "overall_repay_rate": round(overall, 3),
                    "recommend_review": rate >= 0.5,
                    "note": "NOT applied automatically: hard policy changes need human sign-off"})
    return out


# ---------- orchestration ----------
def train(engine, cases) -> dict:
    """Learn from outcomes and update `engine` in place (except hard policy)."""
    pass1 = replay_cases(engine, cases)
    weights = learn_rule_weights(engine, pass1)
    reliab, counts = learn_source_reliability(engine, pass1)
    review = policy_review(engine, pass1)

    for r in engine.rules:
        r.weight = weights.get(r.id, r.weight)
    for sid, rel in reliab.items():
        engine.sources[sid].reliability = rel

    # confidence must be calibrated against the *updated* engine's raw scores
    pass2 = replay_cases(engine, cases)
    cal = fit_calibrator(pass2)
    engine.calibrator = cal
    engine.gate_rejects = cal is not None
    return {"trained_on": len(cases),
            "rule_weights": {r.id: r.weight for r in engine.rules},
            "source_reliability": {s.id: s.reliability for s in engine.sources.values()},
            "source_conflict_counts": counts,
            "calibrator": cal.to_dict() if cal else None,
            "policy_review": review}


def save_state(state: dict, path: str = "learned_state.json"):
    with open(path, "w") as f:
        json.dump(state, f, indent=2)


def evaluate_engine(engine, cases) -> dict:
    traces = replay_cases(engine, cases)
    rep = calibration_report(traces)
    rep["coverage"] = round(sum(t["decision"] != "ESCALATE" for t in traces) / len(traces), 3)
    rep["n"] = len(traces)
    return rep
