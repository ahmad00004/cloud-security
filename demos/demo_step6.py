import random
from trustchain import build_demo_engine
from learning import train, evaluate_engine, save_state
from simulate import make_applicant, observe, sample_outcome

def make_cases(seed, n):
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        a = make_applicant(rng)
        cases.append({"case_id": f"s{seed}-{i}", "evidence": observe(rng, a), "actual": sample_outcome(rng, a)})
    return cases

def new_engine():
    e = build_demo_engine()
    e.max_age_days = {"credit_score": 90, "dti": 90}
    return e

train_cases = make_cases(1, 1500)
test_cases = make_cases(2, 1000)        # never seen during training

before = new_engine()
after = new_engine()
state = train(after, train_cases)
save_state(state)

print("LEARNED")
print("  rule weights      :", state["rule_weights"], "(old: R1 .30, R2 .25, R3 .20, R4 .25)")
print("  source reliability:", state["source_reliability"], "(old: bureau .95, bank .90, self .60)")
print("  conflicts seen    :", state["source_conflict_counts"])
print("\nPOLICY REVIEW (report only, nothing changed)")
for p in state["policy_review"]:
    flag = "REVIEW" if p["recommend_review"] else "ok"
    print(f"  [{flag}] {p['rule']} {p['description']}: {p['applicants_failing']} applicants failed it, "
          f"{p['repay_rate_when_failed']:.0%} repaid (overall {p['overall_repay_rate']:.0%})")

b, a = evaluate_engine(before, test_cases), evaluate_engine(after, test_cases)
print("\nHELD-OUT TEST SET (1000 unseen cases)")
print(f"{'':<26}{'before':>10}{'after':>10}")
for label, key, fmt in [("autonomous coverage", "coverage", "{:.1%}"), ("accuracy (autonomous)", "accuracy", "{:.1%}"),
                        ("mean confidence", "mean_confidence", "{:.1%}"), ("Brier score (lower=better)", "brier", "{:.3f}"),
                        ("ECE (lower=better)", "ece", "{:.3f}")]:
    print(f"{label:<26}{fmt.format(b[key]):>10}{fmt.format(a[key]):>10}")
for et in ("FALSE_REJECT", "FALSE_APPROVE"):
    print(f"{et:<26}{b['error_counts'].get(et, 0):>10}{a['error_counts'].get(et, 0):>10}")
