# TrustChain AI
A decision engine that shows its work. For every decision it saves the evidence it used, where each piece came from, what disagreed, what was missing, and how sure it was. Later, when the real outcome is known, it checks itself against it and adjusts.

Most systems give you Decision: APPROVE and stop there. I wanted one that can answer "why?" afterwards, and that knows when to hand a case to a person instead of guessing.

The demo is loan approval, because it has clear evidence, hard policy rules, and outcomes you can check later (repaid or defaulted). Nothing in the engine is loan-specific though. Swap the sources and rules and it works for claims, fraud, hiring, or anything else that ends in a decision with a later result.

> **Status:** working prototype. Every number below comes from a synthetic data simulator, not real loans. Read the [Limitations](#limitations) before drawing conclusions.

This started as my Smart India Hackathon project. I wanted to understand how a system could check its own decisions against real outcomes and learn from its mistakes, instead of just producing a score. Loan approval was my test case, but the engine isn't tied to it. "The biggest lesson was that better accuracy can just mean the system learned when not to decide."

## What it does

| Requirement | Where | How it's checked |
| Show which evidence was used | `trustchain.py` (`evidence_used` in each trace) | tests, `check_all.py` |
| Track where each fact came from | evidence graph, per-source reliability | tests |
| Detect conflicting evidence | `conflicts.py` | demo 2, tests |
| Estimate confidence | `confidence.py`, plus learned calibration | demo 3, tests |
| Flag missing information | `missing_information`, forces `ESCALATE` | tests |
| Machine-readable trace | one JSON file per decision |`/trace/{id}`|
| Compare prediction to outcome | `feedback.py` | demo 4, tests |
| Work out why a decision was wrong | `attribution.py` | demo 5, tests |
| Update future confidence | `learning.py` | demo 6, held-out test |


## How it works

mermaid
flowchart TD
    A["Evidence<br/>value, source, timestamp"] --> B["Evidence graph"]
    B --> C["Conflict detector"]
    B --> D["Rules and hard policy"]
    C --> E["Confidence"]
    D --> E
    C --> F{"APPROVE / REJECT / ESCALATE"}
    D --> F
    E --> F
    F --> G[("Audit trace")]
    G --> H["Outcome arrives later"]
    H --> I["Error attribution"]
    H --> J["Learning"]
    J --> D
    J --> E
    I --> K["Policy review report"]
    J --> K


Decisions are made in this order:

1. If sources disagree enough to flip a hard policy rule, `ESCALATE`.
2. If a hard policy rule fails, `REJECT`.
3. If required evidence is missing, `ESCALATE`.
4. If weighted rule support is at least 0.6, `APPROVE`, otherwise `REJECT`.
5. If confidence is under 0.5 on an approval (or on a rejection, after learning has run), `ESCALATE`.

So whenever the evidence conflicts, is incomplete, or the engine isn't sure, it escalates to a human.

**Evidence graph.** Each fact is a node linked to the source that provided it. Rules link to the evidence they used, conflicting evidence is linked together, and all of it feeds into the decision. Any decision can answer "which sources influenced this?"

**Conflict detection.** Three kinds: `SOURCE_DISAGREEMENT` (two sources differ by more than 5%), `DECISION_FLIPPING` (the disagreement would change whether a rule passes), and `STALE_EVIDENCE` (older than allowed). A decision-flipping conflict on a hard rule forces `ESCALATE`.

**Confidence.** The product of five numbers between 0 and 1: evidence quality, rule margin, decision margin, conflict factor, and completeness. The trace stores each one along with a plain-language reason, like "25% of rule weight had missing evidence".

**Outcome feedback.** `APPROVE` predicts repayment and `REJECT` predicts default. A wrong call is a `FALSE_APPROVE` or `FALSE_REJECT`. `ESCALATE` makes no prediction, so it isn't scored. The report gives accuracy, Brier score, expected calibration error, and reliability bins.

**Error attribution.** For each wrong decision, the engine is replayed with one thing changed (a rule removed, a source dropped, the threshold moved by up to 0.15) to see if that would have fixed it. Some heuristics are added on top for near-threshold values, missing evidence, conflicts, and stale data. Each error gets a ranked list of causes whose shares add up to 1, or `IRREDUCIBLE_RISK` if nothing explains it.

**Learning.** From recorded outcomes it learns a confidence calibrator (isotonic regression), new rule weights (logistic regression, blended 50/50 with the old ones), and small source-reliability adjustments. It also writes a policy review report. Hard policy rules are never changed automatically.

## Example trace (trimmed)

The credit bureau says 712, but the applicant's own form says 540:

json
{
  "case_id": "loan-0042",
  "decision": "ESCALATE",
  "reason": "sources conflict on hard policy rule(s) ['R1']; human review required",
  "confidence": 0.341,
  "evidence_used": [
    {"id": "e1", "field": "credit_score", "value": 712, "source": "CreditBureau", "source_reliability": 0.95}
  ],
  "policy_constraints": [
    {"rule": "R1", "description": "credit_score >= 600 (policy minimum)", "passed": true}
  ],
  "conflicting_evidence": [
    {"type": "SOURCE_DISAGREEMENT", "field": "credit_score",
     "values": {"e1": 712, "e2": 540},
     "sources": {"e1": "CreditBureau", "e2": "ApplicantForm"}, "severity": 0.187},
    {"type": "DECISION_FLIPPING", "field": "credit_score", "severity": 1.0}
  ],
  "uncertainty": {
    "label": "LOW",
    "factors": {"evidence_quality": 0.855, "rule_margin": 0.981, "decision_margin": 1.0,
                "conflict_factor": 0.406, "completeness": 1.0},
    "drivers": ["conflicting evidence (DECISION_FLIPPING, SOURCE_DISAGREEMENT) lowered confidence by 59%"]
  },
  "outcome": null,
  "error_attribution": null
}

The full trace also has the reasoning path, the raw inputs (so a decision can be replayed), and the evidence graph. When an outcome comes in, `outcome` and `error_attribution` get filled.

## Running it

Needs Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn streamlit pandas numpy scikit-learn pydantic plotly pytest httpx requests
```

To check everything at once:

```bash
python check_all.py
```

This runs the file checks, syntax checks, all 47 tests, each demo, the API (on its own port with temporary data), and the dashboard (headless). It should end with `10/10 checks passed` and `ALL GOOD`.

Individual pieces:

```bash
python -m demos.demo_step2        # conflict detection
python -m demos.demo_step3        # confidence breakdowns
python -m demos.demo_step4        # 300 simulated loans, feedback and calibration
python -m demos.demo_step5        # error attribution
python -m demos.demo_step6        # learning, tested on 1,000 unseen cases
python -m pytest -q               # tests

streamlit run dashboard.py        # click "Generate demo data" in the sidebar
uvicorn api:app --port 8000       # docs at http://127.0.0.1:8000/docs
python -m demos.demo_api          # in a second terminal, runs against the live API
```

### Project layout

```
trustchain/
├── trustchain.py      # models, evidence graph, decision engine, trace
├── conflicts.py       # disagreement, decision flips, stale data
├── confidence.py      # five-factor confidence and drivers
├── feedback.py        # trace store, outcomes, calibration report
├── attribution.py     # counterfactual error attribution
├── learning.py        # calibration, rule weights, source reliability, policy review
├── simulate.py        # synthetic applicants with a hidden true risk
├── api.py             # FastAPI service
├── dashboard.py       # Streamlit dashboard
├── check_all.py       # full health check
├── demos/             # one demo per step, plus an API client
└── tests/
```

---

## Results (synthetic data)

Before learning, on 300 simulated loans: accuracy was 63.5% while average stated confidence was 68%. There were 95 false rejects and 4 false approves. Attribution put about 60% of the false rejects mainly on rule R2 (DTI at most 0.45) and 19% on R1 (credit score at least 600). For the 4 false approves, the optimistic applicant form took the most blame.

After learning, on 1,000 cases that weren't in training:

| Metric | Before | After |
| Autonomous coverage | 90.4% | 54.5% |
| Accuracy on autonomous decisions | 61.6% | 88.6% |
| Brier score (lower is better) | 0.194 | 0.072 |
| Calibration error, ECE (lower is better) | 0.182 | 0.017 |
| False rejects | 329 | 46 |
| False approves | 18 | 16 |

Reading this honestly: confidence became much more accurate (ECE 0.182 to 0.017). Accuracy went up mostly because uncertain cases now get escalated instead of decided, which is why coverage dropped. The engine didn't become a better predictor, it got better at knowing when not to decide. False approvals barely moved.

## REST API

| Endpoint | What it does |
| `POST /decide` | Takes evidence, returns a decision and trace (`?include_graph=true` adds the graph) |
| `POST /outcome` | Records what happened, scores the prediction, attributes the error if it was wrong |
| `GET /trace/{case_id}` | Returns a stored trace |
| `POST /learn` | Retrains from outcome-labelled traces; runs a held-out check once there are 200+ cases |
| `GET /report` | Calibration report over all traces |
| `GET /health` | Status, engine version, calibration state |

```bash
curl -s -X POST http://127.0.0.1:8000/decide -H "Content-Type: application/json" \
  -d '{"case_id":"c-1","evidence":[
        {"field":"credit_score","value":712,"source_id":"bureau"},
        {"field":"dti","value":0.31,"source_id":"bank"},
        {"field":"employment_years","value":3,"source_id":"self"},
        {"field":"income_to_emi","value":5.2,"source_id":"bank"}]}'

curl -s "http://127.0.0.1:8000/trace/c-1?include_graph=false"
```

A few things to know:

- Traces are never overwritten. Reusing a `case_id`, or recording a second outcome, returns `409`.
- `/learn` always retrains from the defaults, so running it repeatedly doesn't compound.
- If an outcome arrives after the engine was retrained, attribution is skipped (with a note), since replaying on a different engine would blame the wrong thing.
- Learned state is saved to `api_state.json` and reloaded on restart. Traces go in `api_traces/`. You can change both with `TRUSTCHAIN_TRACES` and `TRUSTCHAIN_STATE`.

## Design choices

1. Escalate instead of guessing when evidence conflicts, is missing, or confidence is low.
2. Policy belongs to humans. The system points out where a hard rule looks costly but never edits it.
3. Audit trails are append-only.
4. Learning is only judged on data it hasn't seen.
5. Explanations come from replaying the decision, not from a story written afterwards.

## Limitations

- **Synthetic data.** The hidden risk formula in the simulator is my own. The percentages show the mechanisms work, not how a real lender would do. The default rate is also low (about 13%), which makes the hard rules look stricter than they might be.
- **Selection bias.** A real lender rarely finds out whether a rejected applicant would have repaid. The simulator can see that, a real deployment couldn't. It would need a hold-out sample of near-threshold rejections, or the policy review numbers will be skewed.
- **Rule-based, not a neural model.** That's on purpose, for transparency. Learning only adjusts weights, reliabilities, and confidence, never the rules.
- **Source-reliability learning is weak.** In the demo it rests on about 37 conflicts, so the updates are small and not well supported.
- **Attribution is counterfactual, not proof of cause.** It shows what would have flipped a decision. That's a strong hint but not certainty. Four false approves is too few to conclude anything.
- **The confidence weights are starting points,** not derived values. Calibration fixes their output, but only as well as the data allows.
- **A flagged rule isn't necessarily wrong.** Applicants who fail the DTI rule default at about 27% against 13% overall, so the rule carries real signal. Whether to relax it depends on what a default costs versus what a good loan earns.
- **Prototype infrastructure.** File storage, no authentication, one process only (the engine and lock live in memory, so run a single worker).

## Using it for something else

1. Define your `Source` objects and their starting reliabilities in `build_demo_engine()`.
2. Define your `Rule` objects: field, test, weight, `hard=True` for policy constraints, and a `threshold` for margin-based confidence.
3. List the `required_fields` whose absence should escalate.
4. Decide what an outcome is and how a decision maps to a prediction (`evaluate()` in `feedback.py`).
5. Replace `simulate.py` with real data, or keep it for testing.

## Next steps

- Swap file storage for a database, add authentication and rate limiting.
- Handle selection bias when learning (hold-out sampling or reject inference).
- Support non-numeric rules, and learned thresholds that a human approves.
- Let the dashboard read the API's trace store directly.

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 GULAM Ahmad.

## API life cycle

```mermaid
sequenceDiagram
    participant C as Client
    participant API as TrustChain API
    participant E as Engine
    participant S as Trace store
    C->>API: POST /decide with evidence
    API->>E: decide
    E-->>API: decision and audit trace
    API->>S: save trace
    API-->>C: trace
    Note over C,S: later, when reality is known
    C->>API: POST /outcome REPAID or DEFAULTED
    API->>S: attach outcome, score the prediction
    API->>E: attribute the error if wrong
    C->>API: POST /learn
    API->>S: read outcome-labelled traces
    API->>E: retrain, swap engine, version plus 1
```
