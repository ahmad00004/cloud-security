import random, shutil, json
from trustchain import build_demo_engine
from feedback import TraceStore, record_outcome
from attribution import attribute_all, aggregate, format_aggregate
from simulate import make_applicant, observe, sample_outcome

shutil.rmtree("traces", ignore_errors=True)
rng = random.Random(42)
engine = build_demo_engine()
engine.max_age_days = {"credit_score": 90, "dti": 90}
store = TraceStore("traces")

for i in range(300):
    a = make_applicant(rng)
    trace = engine.decide(f"loan-{i:04d}", observe(rng, a))
    store.save(trace)
    record_outcome(store, trace["case_id"], sample_outcome(rng, a))

results = attribute_all(store, engine)
print(f"Attributed {len(results)} wrong decisions")
print(format_aggregate(aggregate(results)))

print("\n--- one example ---")
ex = results[0]
print(ex["case_id"], ex["error_type"], "| primary:", ex["primary_cause"])
for c in ex["causes"][:4]:
    print(f"  {c['share']:.0%}  {c['cause']}:{c['target']}  - {c['how']}")
