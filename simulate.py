"""Synthetic loan applicants with a hidden true risk and noisy, source-dependent evidence."""
import math, random
from datetime import datetime, timezone
from trustchain import Evidence


def make_applicant(rng: random.Random) -> dict:
    cs = min(850, max(450, rng.gauss(670, 70)))
    return {"credit_score": cs, "dti": rng.uniform(0.10, 0.60),
            "employment_years": rng.choice([0, 1, 2, 3, 5, 8]),
            "income_to_emi": rng.uniform(2, 10)}


def default_probability(a: dict) -> float:
    z = (-2.0 + (650 - a["credit_score"]) / 50 + (a["dti"] - 0.35) * 8
         - 0.15 * a["employment_years"] - 0.2 * (a["income_to_emi"] - 5))
    return 1 / (1 + math.exp(-z))


def sample_outcome(rng: random.Random, a: dict) -> str:
    return "DEFAULTED" if rng.random() < default_probability(a) else "REPAID"


def observe(rng: random.Random, a: dict) -> list[Evidence]:
    """What the engine actually sees: bureau/bank are accurate, applicant form is optimistic."""
    now = datetime.now(timezone.utc).isoformat()
    ev = [Evidence("e1", "credit_score", round(a["credit_score"] + rng.gauss(0, 8)), "bureau", now),
          Evidence("e2", "dti", round(max(0.0, a["dti"] + rng.gauss(0, 0.02)), 3), "bank", now)]
    emp = a["employment_years"] + (rng.randint(1, 3) if rng.random() < 0.3 else 0)
    ev.append(Evidence("e3", "employment_years", emp, "self", now))
    if rng.random() > 0.10:
        ev.append(Evidence("e4", "income_to_emi", round(a["income_to_emi"] + rng.gauss(0, 0.3), 2), "bank", now))
    if rng.random() < 0.40:
        ev.append(Evidence("e5", "credit_score", round(a["credit_score"] + rng.gauss(25, 30)), "self", now))
    return ev
