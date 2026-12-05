import pytest
from datetime import datetime, timezone
from trustchain import Evidence, build_demo_engine
from feedback import TraceStore, record_outcome, calibration_report, evaluate

now = datetime.now(timezone.utc).isoformat()
def trace_for(cs=780, dti=0.2, emp=8, inc=9, cid="c1"):
    ev = [Evidence("e1","credit_score",cs,"bureau",now), Evidence("e2","dti",dti,"bank",now),
          Evidence("e3","employment_years",emp,"self",now), Evidence("e4","income_to_emi",inc,"bank",now)]
    return build_demo_engine().decide(cid, ev)

def test_evaluate_mapping():
    assert evaluate("APPROVE", "REPAID") == ("REPAID", True, None)
    assert evaluate("APPROVE", "DEFAULTED") == ("REPAID", False, "FALSE_APPROVE")
    assert evaluate("REJECT", "DEFAULTED") == ("DEFAULTED", True, None)
    assert evaluate("REJECT", "REPAID") == ("DEFAULTED", False, "FALSE_REJECT")
    assert evaluate("ESCALATE", "REPAID") == (None, None, None)

def test_store_roundtrip(tmp_path):
    s = TraceStore(str(tmp_path)); t = trace_for(); s.save(t)
    assert s.load("c1")["trace_id"] == t["trace_id"] and len(s.all()) == 1

def test_outcome_written_to_trace(tmp_path):
    s = TraceStore(str(tmp_path)); s.save(trace_for())
    out = record_outcome(s, "c1", "DEFAULTED")
    saved = s.load("c1")["outcome"]
    assert saved["correct"] is False and saved["error_type"] == "FALSE_APPROVE"
    assert out["confidence_error"] > 0.5            # confident and wrong

def test_escalated_not_scored(tmp_path):
    s = TraceStore(str(tmp_path)); s.save(trace_for(cs=540, cid="c2")); s.save(trace_for(cs=780, cid="c1"))
    t = trace_for(cid="c3"); t["decision"] = "ESCALATE"; s.save(t)
    for c in ["c1", "c2", "c3"]: record_outcome(s, c, "REPAID")
    r = calibration_report(s.all())
    assert r["scored"] == 2 and r["not_scored_escalated"] == 1

def test_invalid_outcome_rejected(tmp_path):
    s = TraceStore(str(tmp_path)); s.save(trace_for())
    with pytest.raises(ValueError): record_outcome(s, "c1", "MAYBE")

def test_brier_perfect_and_worst():
    def fake(conf, correct): return {"confidence": conf, "outcome": {"scored": True, "correct": correct, "error_type": None}}
    assert calibration_report([fake(1.0, True)])["brier"] == 0
    assert calibration_report([fake(1.0, False)])["brier"] == 1