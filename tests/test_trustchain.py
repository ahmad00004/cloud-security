"""Run with:  python3 -m pytest -v"""
import json
from datetime import datetime, timezone, timedelta
from trustchain import Evidence, build_demo_engine

NOW = datetime.now(timezone.utc)
iso = lambda d=0: (NOW - timedelta(days=d)).isoformat()


def engine():
    e = build_demo_engine()
    e.max_age_days = {"credit_score": 90, "dti": 90}
    return e


def case(cs=712, dti=0.31, emp=3, inc=5.2, cs_src="bureau", age=0, extra=()):
    ev = [Evidence("e1", "credit_score", cs, cs_src, iso(age)),
          Evidence("e2", "dti", dti, "bank", iso()),
          Evidence("e3", "employment_years", emp, "self", iso())]
    if inc is not None:
        ev.append(Evidence("e4", "income_to_emi", inc, "bank", iso()))
    return ev + list(extra)


# ---------- Step 1: decisions, provenance, trace ----------
def test_clean_case_approves():
    t = engine().decide("t", case(cs=780, dti=0.2, emp=8, inc=9))
    assert t["decision"] == "APPROVE"


def test_hard_policy_failure_rejects():
    assert engine().decide("t", case(cs=550))["decision"] == "REJECT"
    assert engine().decide("t", case(dti=0.60))["decision"] == "REJECT"


def test_missing_evidence_escalates_and_is_reported():
    t = engine().decide("t", case(inc=None))
    assert t["decision"] == "ESCALATE"
    assert t["missing_information"] == ["income_to_emi"]


def test_every_evidence_item_has_provenance():
    t = engine().decide("t", case())
    for item in t["evidence_used"]:
        assert item["source"] and 0 <= item["source_reliability"] <= 1
    provided_by = [e for e in t["graph"]["edges"] if e["rel"] == "provided_by"]
    assert len(provided_by) == 4


def test_trace_is_json_serialisable_with_required_keys():
    t = engine().decide("t", case())
    json.dumps(t)
    for k in ["trace_id", "decision", "evidence_used", "reasoning_path", "policy_constraints",
              "missing_information", "conflicting_evidence", "uncertainty", "graph"]:
        assert k in t


def test_graph_edges_reference_existing_nodes():
    g = engine().decide("t", case())["graph"]
    ids = {n["id"] for n in g["nodes"]}
    assert all(e["from"] in ids and e["to"] in ids for e in g["edges"])


# ---------- Step 2: conflicts ----------
def test_hard_rule_conflict_escalates():
    t = engine().decide("t", case(extra=[Evidence("e5", "credit_score", 540, "self", iso())]))
    assert t["decision"] == "ESCALATE"
    assert any(c["type"] == "DECISION_FLIPPING" and c["hard"] for c in t["conflicting_evidence"])


def test_tiny_gap_is_not_a_conflict():
    t = engine().decide("t", case(extra=[Evidence("e7", "credit_score", 715, "self", iso())]))
    assert t["conflicting_evidence"] == []


def test_stale_evidence_flagged():
    t = engine().decide("t", case(age=200))
    assert [c["type"] for c in t["conflicting_evidence"]] == ["STALE_EVIDENCE"]


def test_conflict_edge_added_to_graph():
    t = engine().decide("t", case(extra=[Evidence("e6", "employment_years", 1, "bank", iso())]))
    assert any(e["rel"] == "conflicts_with" for e in t["graph"]["edges"])


# ---------- Step 3: confidence ----------
def conf(**kw):
    return engine().decide("t", case(**kw))["confidence"]


def test_confidence_in_range_and_strong_case_is_high():
    assert 0 <= conf() <= 1
    assert conf(cs=780, dti=0.2, emp=8, inc=9) >= 0.75


def test_borderline_values_lower_confidence():
    assert conf(cs=605, dti=0.44, emp=2, inc=4.1) < conf(cs=780, dti=0.2, emp=8, inc=9)


def test_conflict_lowers_confidence():
    with_conflict = conf(extra=[Evidence("e6", "employment_years", 1, "bank", iso())])
    assert with_conflict < conf()


def test_stale_data_lowers_confidence():
    assert conf(age=200) < conf()


def test_missing_evidence_lowers_confidence():
    assert conf(inc=None) < conf()


def test_low_reliability_source_lowers_confidence():
    assert conf(cs_src="self") < conf(cs_src="bureau")


def test_low_confidence_approval_is_escalated():
    t = engine().decide("t", case(extra=[Evidence("e6", "employment_years", 1, "bank", iso())]))
    assert t["uncertainty"]["score"] < 0.5 and t["decision"] == "ESCALATE"


def test_drivers_explain_every_penalty():
    u = engine().decide("t", case(inc=None, age=200))["uncertainty"]
    text = " ".join(u["drivers"])
    assert "missing" in text and "stale" in text