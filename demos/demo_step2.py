import json
from datetime import datetime, timezone, timedelta
from trustchain import Evidence, Source, Rule, DecisionEngine, build_demo_engine

now = datetime.now(timezone.utc)
iso = lambda d=0: (now - timedelta(days=d)).isoformat()
engine = build_demo_engine()
engine.max_age_days = {"credit_score": 90, "dti": 90}

def show(title, trace):
    print(f"\n=== {title} ===")
    print("decision:", trace["decision"], "|", trace["reason"])
    for c in trace["conflicting_evidence"]:
        print(" -", c["type"], c["field"], c.get("values", c.get("age_days")), "severity", c["severity"])

base = [Evidence("e2","dti",0.31,"bank",iso()), Evidence("e3","employment_years",3,"self",iso()),
        Evidence("e4","income_to_emi",5.2,"bank",iso())]

# A: no conflicts
show("A: clean case", engine.decide("A", base + [Evidence("e1","credit_score",712,"bureau",iso())]))
# B: bureau 712 vs applicant 540 -> flips hard rule R1
show("B: hard-rule conflict", engine.decide("B", base + [Evidence("e1","credit_score",712,"bureau",iso()),
                                                         Evidence("e5","credit_score",540,"self",iso())]))
# C: soft-rule conflict (employment), no hard conflict
show("C: soft-rule conflict", engine.decide("C", base + [Evidence("e1","credit_score",712,"bureau",iso()),
                                                         Evidence("e6","employment_years",1,"bank",iso())]))
# D: stale bureau data
show("D: stale evidence", engine.decide("D", base + [Evidence("e1","credit_score",712,"bureau",iso(200))]))
# E: small gap within tolerance -> ignored
show("E: tiny gap ignored", engine.decide("E", base + [Evidence("e1","credit_score",712,"bureau",iso()),
                                                       Evidence("e7","credit_score",715,"self",iso())]))
