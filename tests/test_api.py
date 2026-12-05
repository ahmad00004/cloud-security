import random
from fastapi.testclient import TestClient
from api import create_app
from simulate import make_applicant, observe, sample_outcome


def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "traces"), str(tmp_path / "state.json")))


def ev(cs=712, dti=0.31, emp=3, inc=5.2):
    return [{"field": "credit_score", "value": cs, "source_id": "bureau"},
            {"field": "dti", "value": dti, "source_id": "bank"},
            {"field": "employment_years", "value": emp, "source_id": "self"},
            {"field": "income_to_emi", "value": inc, "source_id": "bank"}]


def seed(c, n, seed_=7):
    rng = random.Random(seed_)
    for i in range(n):
        a = make_applicant(rng)
        body = [{"field": e.field, "value": e.value, "source_id": e.source_id, "observed_at": e.observed_at}
                for e in observe(rng, a)]
        assert c.post("/decide", json={"case_id": f"c{i}", "evidence": body}).status_code == 200
        assert c.post("/outcome", json={"case_id": f"c{i}", "actual": sample_outcome(rng, a)}).status_code == 200


def test_health(tmp_path):
    h = client(tmp_path).get("/health").json()
    assert h["status"] == "ok" and h["calibrated"] is False and "bureau" in h["sources"]


def test_decide_returns_audit_trace(tmp_path):
    r = client(tmp_path).post("/decide", json={"case_id": "a1", "evidence": ev(780, 0.2, 8, 9)})
    t = r.json()
    assert r.status_code == 200 and t["decision"] == "APPROVE" and "graph" not in t
    for k in ("evidence_used", "reasoning_path", "conflicting_evidence", "uncertainty", "confidence"):
        assert k in t
    assert "graph" in client(tmp_path).post("/decide?include_graph=true",
                                            json={"case_id": "a2", "evidence": ev()}).json()


def test_missing_evidence_escalates(tmp_path):
    body = ev()[:3]
    t = client(tmp_path).post("/decide", json={"evidence": body}).json()
    assert t["decision"] == "ESCALATE" and t["missing_information"] == ["income_to_emi"]


def test_duplicate_case_id_is_rejected(tmp_path):
    c = client(tmp_path)
    assert c.post("/decide", json={"case_id": "d", "evidence": ev()}).status_code == 200
    assert c.post("/decide", json={"case_id": "d", "evidence": ev()}).status_code == 409


def test_bad_input_is_422(tmp_path):
    c = client(tmp_path)
    assert c.post("/decide", json={"evidence": [{"field": "dti", "value": 0.3, "source_id": "nope"}]}).status_code == 422
    assert c.post("/decide", json={"evidence": []}).status_code == 422
    assert c.post("/decide", json={"evidence": [{"field": "credit_score", "value": "high",
                                                 "source_id": "bureau"}]}).status_code == 422
    assert c.post("/decide", json={"evidence": [{"field": "dti", "value": 0.3, "source_id": "bank",
                                                 "observed_at": "yesterday"}]}).status_code == 422


def test_outcome_flow_and_validation(tmp_path):
    c = client(tmp_path)
    assert c.post("/outcome", json={"case_id": "zzz", "actual": "REPAID"}).status_code == 404
    c.post("/decide", json={"case_id": "o1", "evidence": ev(780, 0.2, 8, 9)})
    assert c.post("/outcome", json={"case_id": "o1", "actual": "MAYBE"}).status_code == 422
    r = c.post("/outcome", json={"case_id": "o1", "actual": "REPAID"}).json()
    assert r["outcome"]["correct"] is True and r["error_attribution"] is None
    assert c.post("/outcome", json={"case_id": "o1", "actual": "DEFAULTED"}).status_code == 409


def test_wrong_decision_is_attributed(tmp_path):
    c = client(tmp_path)
    c.post("/decide", json={"case_id": "w1", "evidence": ev(cs=595)})          # rejected on hard rule R1
    r = c.post("/outcome", json={"case_id": "w1", "actual": "REPAID"}).json()
    assert r["outcome"]["error_type"] == "FALSE_REJECT"
    assert r["error_attribution"]["primary_cause"].endswith(":R1")
    assert c.get("/trace/w1").json()["error_attribution"]["error_type"] == "FALSE_REJECT"


def test_get_trace(tmp_path):
    c = client(tmp_path)
    c.post("/decide", json={"case_id": "g1", "evidence": ev()})
    assert c.get("/trace/g1").json()["case_id"] == "g1" and "graph" in c.get("/trace/g1").json()
    assert "graph" not in c.get("/trace/g1?include_graph=false").json()
    assert c.get("/trace/nope").status_code == 404


def test_learn_requires_enough_outcomes(tmp_path):
    c = client(tmp_path)
    seed(c, 30)
    assert c.post("/learn", json={"min_cases": 100}).status_code == 409


def test_learn_updates_engine_persists_and_reports_holdout(tmp_path):
    c = client(tmp_path)
    seed(c, 260)
    c.post("/decide", json={"case_id": "pending", "evidence": ev(cs=595)})   # decided before retraining
    r = c.post("/learn").json()
    assert r["engine_version"] == 2 and r["calibrator_fitted"] and r["holdout"]["n"] == 52
    assert r["holdout"]["after"]["ece"] < r["holdout"]["before"]["ece"]
    assert abs(sum(r["rule_weights"].values()) - 1) < 0.02
    t = c.post("/decide", json={"case_id": "post", "evidence": ev()}).json()
    assert "raw_score" in t["uncertainty"] and t["engine_version"] == 2
    late = c.post("/outcome", json={"case_id": "pending", "actual": "REPAID"}).json()
    assert late["error_attribution"] is None and "retrained" in late["note"]
    # restart: a new app on the same files comes back already calibrated
    c2 = TestClient(create_app(str(tmp_path / "traces"), str(tmp_path / "state.json")))
    h = c2.get("/health").json()
    assert h["calibrated"] is True and h["engine_version"] == 2


def test_report(tmp_path):
    c = client(tmp_path)
    seed(c, 40)
    r = c.get("/report").json()
    assert r["total_traces"] == 40 and "ece" in r
