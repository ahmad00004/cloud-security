"""TrustChain AI - Step 4: outcome feedback.

- TraceStore: persists decision traces as JSON files
- record_outcome: attaches the real outcome and scores the prediction
- calibration_report: accuracy, Brier score, ECE and reliability bins
"""
from __future__ import annotations
import json
import re
from datetime import datetime, timezone
from pathlib import Path

VALID_OUTCOMES = {"REPAID", "DEFAULTED"}
BIN_EDGES = [0.0, 0.5, 0.7, 0.85, 1.0001]


class TraceStore:
    def __init__(self, root: str = "traces"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, case_id: str) -> Path:
        return self.root / (re.sub(r"[^A-Za-z0-9_.-]", "_", case_id) + ".json")

    def save(self, trace: dict) -> Path:
        p = self._path(trace["case_id"])
        p.write_text(json.dumps(trace, indent=2))
        return p

    def load(self, case_id: str) -> dict:
        return json.loads(self._path(case_id).read_text())

    def all(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted(self.root.glob("*.json"))]


def evaluate(decision: str, actual: str) -> tuple:
    """Return (predicted_outcome, correct, error_type)."""
    if decision == "APPROVE":
        ok = actual == "REPAID"
        return "REPAID", ok, None if ok else "FALSE_APPROVE"
    if decision == "REJECT":
        ok = actual == "DEFAULTED"
        return "DEFAULTED", ok, None if ok else "FALSE_REJECT"
    return None, None, None          # ESCALATE: no autonomous prediction, not scored


def record_outcome(store: TraceStore, case_id: str, actual: str) -> dict:
    if actual not in VALID_OUTCOMES:
        raise ValueError(f"actual must be one of {sorted(VALID_OUTCOMES)}")
    trace = store.load(case_id)
    predicted, correct, error_type = evaluate(trace["decision"], actual)
    trace["outcome"] = {
        "actual": actual,
        "predicted": predicted,
        "scored": correct is not None,
        "correct": correct,
        "error_type": error_type,
        "confidence_at_decision": trace["confidence"],
        # positive = overconfident wrong call; negative = underconfident right call
        "confidence_error": None if correct is None else round(trace["confidence"] - (1.0 if correct else 0.0), 3),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    store.save(trace)
    return trace["outcome"]


def calibration_report(traces: list[dict]) -> dict:
    scored = [t for t in traces if t.get("outcome") and t["outcome"]["scored"]]
    report = {
        "total_traces": len(traces),
        "with_outcome": sum(1 for t in traces if t.get("outcome")),
        "scored": len(scored),
        "not_scored_escalated": sum(1 for t in traces if t.get("outcome") and not t["outcome"]["scored"]),
        "error_counts": {},
        "bins": [],
    }
    if not scored:
        return report

    conf = [t["confidence"] for t in scored]
    hit = [1.0 if t["outcome"]["correct"] else 0.0 for t in scored]
    n = len(scored)
    report["accuracy"] = round(sum(hit) / n, 3)
    report["mean_confidence"] = round(sum(conf) / n, 3)
    report["brier"] = round(sum((c - h) ** 2 for c, h in zip(conf, hit)) / n, 4)
    for t in scored:
        et = t["outcome"]["error_type"]
        if et:
            report["error_counts"][et] = report["error_counts"].get(et, 0) + 1

    ece = 0.0
    for lo, hi in zip(BIN_EDGES, BIN_EDGES[1:]):
        idx = [i for i, c in enumerate(conf) if lo <= c < hi]
        if not idx:
            continue
        acc = sum(hit[i] for i in idx) / len(idx)
        avg_c = sum(conf[i] for i in idx) / len(idx)
        ece += len(idx) / n * abs(acc - avg_c)
        report["bins"].append({"range": f"{lo:.2f}-{min(hi, 1.0):.2f}", "n": len(idx),
                               "avg_confidence": round(avg_c, 3), "accuracy": round(acc, 3),
                               "gap": round(avg_c - acc, 3)})
    report["ece"] = round(ece, 4)
    return report


def format_report(r: dict) -> str:
    lines = [f"Traces: {r['total_traces']}  with outcome: {r['with_outcome']}  "
             f"scored: {r['scored']}  escalated (not scored): {r['not_scored_escalated']}"]
    if not r["scored"]:
        return "\n".join(lines + ["No scored decisions yet."])
    lines += [f"Accuracy: {r['accuracy']:.1%}   Mean confidence: {r['mean_confidence']:.1%}",
              f"Brier score: {r['brier']} (lower is better)   ECE: {r['ece']} (0 = perfectly calibrated)",
              f"Errors: {r['error_counts'] or 'none'}", "",
              f"{'confidence bin':<15}{'n':>5}{'avg conf':>11}{'accuracy':>10}{'gap':>8}"]
    for b in r["bins"]:
        lines.append(f"{b['range']:<15}{b['n']:>5}{b['avg_confidence']:>11.2f}{b['accuracy']:>10.2f}{b['gap']:>+8.2f}")
    lines.append("\ngap > 0 means overconfident in that bin; gap < 0 means underconfident.")
    return "\n".join(lines)