"""Talks to a running TrustChain API.   Start the server first:  uvicorn api:app"""
import json
import random
import requests
from simulate import make_applicant, observe, sample_outcome

BASE = "http://127.0.0.1:8001"
rng = random.Random(11)

def post(path, body=None):
    r = requests.post(BASE + path, json=body)
    return r.status_code, r.json()

print("health:", requests.get(BASE + "/health").json())

# 1. one decision with a deliberate conflict (bureau says 712, applicant says 540)
code, t = post("/decide", {"case_id": "demo-conflict", "evidence": [
    {"field": "credit_score", "value": 712, "source_id": "bureau"},
    {"field": "credit_score", "value": 540, "source_id": "self"},
    {"field": "dti", "value": 0.31, "source_id": "bank"},
    {"field": "employment_years", "value": 3, "source_id": "self"},
    {"field": "income_to_emi", "value": 5.2, "source_id": "bank"}]})
print(f"\n/decide -> {code}: {t['decision']} (confidence {t['confidence']}) | {t['reason']}")
print("conflicts:", [c["type"] for c in t["conflicting_evidence"]])

# 2. a clear rejection that turns out to be wrong -> error attribution
post("/decide", {"case_id": "demo-wrong", "evidence": [
    {"field": "credit_score", "value": 595, "source_id": "bureau"},
    {"field": "dti", "value": 0.2, "source_id": "bank"},
    {"field": "employment_years", "value": 8, "source_id": "self"},
    {"field": "income_to_emi", "value": 9, "source_id": "bank"}]})
code, o = post("/outcome", {"case_id": "demo-wrong", "actual": "REPAID"})
print(f"\n/outcome -> {code}: {o['outcome']['error_type']}; primary cause: {o['error_attribution']['primary_cause']}")

# 3. feed 300 simulated loans with outcomes, then learn
print("\nsending 300 simulated loans with outcomes...")
for i in range(300):
    a = make_applicant(rng)
    body = [{"field": e.field, "value": e.value, "source_id": e.source_id, "observed_at": e.observed_at}
            for e in observe(rng, a)]
    post("/decide", {"case_id": f"sim-{i:04d}", "evidence": body})
    post("/outcome", {"case_id": f"sim-{i:04d}", "actual": sample_outcome(rng, a)})

code, r = post("/learn")
print(f"/learn -> {code}: engine v{r['engine_version']}, trained on {r['trained_on']}, calibrated={r['calibrator_fitted']}")
print("rule weights:", r["rule_weights"])
if r["holdout"]:
    h = r["holdout"]
    print(f"held-out ({h['n']} newest cases)  before: {h['before']}\n{'':>31}after:  {h['after']}")

print("\n/report:", {k: v for k, v in requests.get(BASE + "/report").json().items() if k != "bins"})
print("/trace/demo-conflict decision:", requests.get(BASE + "/trace/demo-conflict?include_graph=false").json()["decision"])
