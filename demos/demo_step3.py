from datetime import datetime, timezone, timedelta
from trustchain import Evidence, build_demo_engine

now = datetime.now(timezone.utc)
iso = lambda d=0: (now - timedelta(days=d)).isoformat()
engine = build_demo_engine()
engine.max_age_days = {"credit_score": 90, "dti": 90}

def show(title, ev):
    t = engine.decide(title, ev)
    u = t["uncertainty"]
    print(f"\n=== {title} ===\n{t['decision']} | confidence {u['score']} ({u['label']}) | {t['reason']}")
    print("  factors:", u["factors"])
    for d in u["drivers"]:
        print("  -", d)

def case(cs=712, dti=0.31, emp=3, inc=5.2, cs_src="bureau", extra=(), age=0):
    ev = [Evidence("e1","credit_score",cs,cs_src,iso(age)), Evidence("e2","dti",dti,"bank",iso()),
          Evidence("e3","employment_years",emp,"self",iso())]
    if inc is not None: ev.append(Evidence("e4","income_to_emi",inc,"bank",iso()))
    return ev + list(extra)

show("A: strong, clean", case(cs=780, dti=0.20, emp=8, inc=9))
show("B: borderline values", case(cs=605, dti=0.44, emp=2, inc=4.1))
show("C: soft conflict", case(extra=[Evidence("e6","employment_years",1,"bank",iso())]))
show("D: stale bureau data", case(age=200))
show("E: hard conflict", case(extra=[Evidence("e5","credit_score",540,"self",iso())]))
show("F: income missing", case(inc=None))
show("G: only low-reliability credit source", case(cs_src="self"))
