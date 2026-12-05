import random
from trustchain import build_demo_engine
from learning import (Calibrator, fit_calibrator, learn_rule_weights, policy_review, train,
                      replay_cases, evaluate_engine)
from simulate import make_applicant, observe, sample_outcome


def cases(seed, n):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a = make_applicant(rng)
        out.append({"case_id": f"t{seed}-{i}", "evidence": observe(rng, a), "actual": sample_outcome(rng, a)})
    return out


def engine():
    e = build_demo_engine()
    e.max_age_days = {"credit_score": 90, "dti": 90}
    return e


def test_calibrator_is_bounded_and_monotone():
    cal = Calibrator([0.2, 0.5, 0.9], [0.1, 0.5, 0.95])
    assert 0.02 <= cal(0.0) <= cal(0.5) <= cal(1.0) <= 0.98


def test_calibrator_needs_enough_data():
    assert fit_calibrator(replay_cases(engine(), cases(1, 20))) is None


def test_weights_stay_normalised_and_positive():
    e = engine()
    w = learn_rule_weights(e, replay_cases(e, cases(1, 400)))
    assert abs(sum(w.values()) - 1) < 0.02 and all(v > 0 for v in w.values())


def test_policy_review_reports_but_never_changes_hard_rules():
    e = engine()
    hard_before = [(r.id, r.hard, r.threshold) for r in e.rules]
    state = train(e, cases(1, 600))
    assert [(r.id, r.hard, r.threshold) for r in e.rules] == hard_before
    assert all("NOT applied" in p["note"] for p in state["policy_review"])


def test_training_improves_calibration_on_unseen_data():
    before, after = engine(), engine()
    train(after, cases(1, 1200))
    test = cases(2, 800)
    b, a = evaluate_engine(before, test), evaluate_engine(after, test)
    assert a["ece"] < b["ece"] and a["brier"] < b["brier"]


def test_calibrated_trace_keeps_raw_score():
    e = engine(); train(e, cases(1, 600))
    c = cases(3, 1)[0]
    t = e.decide("x", c["evidence"])
    assert "raw_score" in t["uncertainty"] and t["confidence"] == t["uncertainty"]["score"]


def test_default_engine_behaviour_unchanged():
    e = engine()
    assert e.calibrator is None and e.gate_rejects is False
