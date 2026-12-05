from datetime import datetime, timezone
from trustchain import Evidence, build_demo_engine
from feedback import TraceStore, record_outcome
from attribution import attribute_trace, attribute_all, aggregate

now = datetime.now(timezone.utc).isoformat()

def make(cs=780, dti=0.2, emp=8, inc=9, cid="c1"):
    eng = build_demo_engine()
    ev = [Evidence("e1","credit_score",cs,"bureau",now), Evidence("e2","dti",dti,"bank",now),
          Evidence("e3","employment_years",emp,"self",now), Evidence("e4","income_to_emi",inc,"bank",now)]
    return eng, eng.decide(cid, ev)

def scored(tmp_path, trace, actual):
    s = TraceStore(str(tmp_path)); s.save(trace); record_outcome(s, trace["case_id"], actual)
    return s, s.load(trace["case_id"])

def test_correct_decision_has_no_attribution(tmp_path):
    eng, t = make()
    _, t = scored(tmp_path, t, "REPAID")
    assert attribute_trace(t, eng) is None

def test_false_reject_blames_the_rule_and_threshold_proximity(tmp_path):
    eng, t = make(cs=595)
    assert t["decision"] == "REJECT"
    _, t = scored(tmp_path, t, "REPAID")
    a = attribute_trace(t, eng)
    keys = {f"{c['cause']}:{c['target']}" for c in a["causes"]}
    assert "RULE_TOO_STRICT:R1" in keys and "NEAR_THRESHOLD:R1" in keys
    assert a["primary_cause"].endswith(":R1")

def test_shares_sum_to_one_and_engine_not_mutated(tmp_path):
    eng, t = make(cs=620, dti=0.40, emp=3, inc=4.1)
    n_rules, thr = len(eng.rules), eng.threshold
    _, t = scored(tmp_path, t, "DEFAULTED")
    a = attribute_trace(t, eng)
    assert a["error_type"] == "FALSE_APPROVE"
    assert abs(sum(c["share"] for c in a["causes"]) - 1) < 0.01
    assert len(eng.rules) == n_rules and eng.threshold == thr

def test_unexplained_miss_is_irreducible(tmp_path):
    eng, t = make(cs=800, dti=0.15, emp=8, inc=9.5)
    _, t = scored(tmp_path, t, "DEFAULTED")
    assert attribute_trace(t, eng)["primary_cause"] == "IRREDUCIBLE_RISK:outcome"

def test_attribute_all_writes_into_trace_and_aggregates(tmp_path):
    eng, t = make(cs=595)
    s, _ = scored(tmp_path, t, "REPAID")
    res = attribute_all(s, eng)
    assert s.load("c1")["error_attribution"]["error_type"] == "FALSE_REJECT"
    assert aggregate(res)["FALSE_REJECT"]["n"] == 1
