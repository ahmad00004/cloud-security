import random, shutil
from trustchain import build_demo_engine
from feedback import TraceStore, record_outcome, calibration_report, format_report
from simulate import make_applicant, observe, sample_outcome

shutil.rmtree("traces", ignore_errors=True)
rng = random.Random(42)
engine = build_demo_engine()
engine.max_age_days = {"credit_score": 90, "dti": 90}
store = TraceStore("traces")

N = 300
for i in range(N):
    a = make_applicant(rng)
    trace = engine.decide(f"loan-{i:04d}", observe(rng, a))
    store.save(trace)
    record_outcome(store, trace["case_id"], sample_outcome(rng, a))   # arrives "later" in real life

traces = store.all()
dec = {}
for t in traces: dec[t["decision"]] = dec.get(t["decision"], 0) + 1
print("Decisions:", dec, "\n")
print(format_report(calibration_report(traces)))