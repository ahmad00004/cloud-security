# TrustChain AI: a self-auditing decision engine

**An AI decision engine that explains every decision with an evidence trail, flags conflicts and uncertainty, and learns from real outcomes.**

Most AI systems output `Decision: APPROVE` and nothing else. TrustChain AI outputs the decision **plus a
machine-readable audit trail** (the evidence used, where each fact came from, what conflicted, what was
missing, how confident it is and why) and then **checks itself against what actually happened** and learns
from its mistakes.

The demo domain is **loan approval**, chosen because it has clear evidence, hard policy rules and real
outcomes (repaid or defaulted). The engine is domain-independent: swap the sources and rules to use it for
claims, fraud, hiring or anything else that ends in a decision with a later outcome.

> **Status:** working prototype. All numbers below come from a **synthetic data simulator**, not real
> loans. See [Limitations](#limitations) before drawing conclusions.

---

## What it does

| Challenge requirement | Where it lives | How it is verified |
|---|---|---|
| Identify evidence used | `trustchain.py`, `evidence_used` in every trace | tests + `check_all.py` |
| Track source provenance | evidence graph, `provided_by` edges, per-source reliability | tests |
| Detect conflicting evidence | `conflicts.py` (disagreement, decision-flipping, stale data) | demo 2, tests |
| Estimate confidence | `confidence.py` (five factors) + learned calibration | demo 3, tests |
| Identify missing information | `missing_information`, forces `ESCALATE` | tests |
| Machine-readable decision trace | one JSON per decision | API `/trace/{id}` |
| Compare predicted vs actual outcome | `feedback.py` | demo 4, tests |
| Error attribution | `attribution.py` (counterfactual replay) | demo 5, tests |
| Update future decision confidence | `learning.py` (calibration, weights, reliability) | demo 6, held-out test |

---

## Architecture

```mermaid
flowchart TD
    A["Evidence from sources<br/>value, source, timestamp"] --> B["Evidence graph<br/>provenance links"]
    B --> C["Conflict detector<br/>disagreement, decision flips, stale data"]
    B --> D["Rules and hard policy<br/>weighted support"]
    C --> E["Confidence<br/>5 factors, then calibration"]
    D --> E
    C --> F{"Decision<br/>APPROVE, REJECT or ESCALATE"}
    D --> F
    E --> F
    F --> G[("Audit trace<br/>one JSON per decision")]
    G --> H["Outcome recorded later<br/>REPAID or DEFAULTED"]
    H --> I["Error attribution<br/>counterfactual replay"]
    H --> J["Learning<br/>weights, source reliability, calibration"]
    J -->|"updated weights and reliability"| D
    J -->|"calibrator"| E
    I --> K["Policy review report<br/>humans decide"]
    J --> K
```

### How a decision is made (in priority order)

| Step | Condition | Result |
|---|---|---|
| 1 | Sources disagree enough to flip a **hard policy** rule | `ESCALATE` |
| 2 | A hard policy rule fails | `REJECT` |
| 3 | Required evidence is missing | `ESCALATE` |
| 4 | Weighted rule support is at least the threshold (0.6) | `APPROVE`, otherwise `REJECT` |
| 5 | Confidence is below 0.5 on an approval (and on a rejection after learning) | `ESCALATE` |

The engine **escalates to a human instead of guessing** whenever the evidence is conflicting, incomplete
or low-confidence.

### Life cycle through the API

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

---

## Example audit trace (trimmed)

A case where the credit bureau says 712 but the applicant's own form says 540:

```json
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
```

The real trace also contains the full reasoning path, the raw inputs (so any decision can be replayed) and
the evidence graph. Once an outcome arrives, `outcome` and `error_attribution` are filled in.

---

## Quick start

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn streamlit pandas numpy scikit-learn pydantic plotly pytest httpx requests
```

### Verify everything in one command

```bash
python check_all.py
```

It checks the files, syntax, all 47 tests, every demo's expected output, the live API (own port, temporary
data) and the dashboard (headless). Expected ending: `10/10 checks passed` and `ALL GOOD`.

### Run the pieces

```bash
python -m demos.demo_step2        # conflict detection scenarios
python -m demos.demo_step3        # confidence breakdowns
python -m demos.demo_step4        # 300 simulated loans: outcome feedback and calibration report
python -m demos.demo_step5        # error attribution on the wrong decisions
python -m demos.demo_step6        # learning, evaluated on 1,000 unseen cases
python -m pytest -q         # 47 tests

streamlit run dashboard.py  # audit dashboard (click "Generate demo data" in the sidebar)

uvicorn api:app --port 8000 # REST API; interactive docs at http://127.0.0.1:8000/docs
python -m demos.demo_api          # (second terminal) drives the running API end to end
```

---

## Project structure

```
trustchain/
├── trustchain.py      # models, evidence graph, decision engine, trace
├── conflicts.py       # source disagreement, decision-flipping conflicts, staleness
├── confidence.py      # five-factor confidence score and plain-language drivers
├── feedback.py        # trace store, outcome recording, calibration report
├── attribution.py     # counterfactual error attribution
├── learning.py        # calibration, rule weights, source reliability, policy review
├── simulate.py        # synthetic applicants with a hidden true risk
├── api.py             # FastAPI service
├── dashboard.py       # Streamlit audit dashboard
├── check_all.py       # full health check
├── pytest.ini
├── demos/             # one demo per build step, plus an API client demo
└── tests/             # 47 tests
```

---

## How each part works

**Evidence graph.** Every fact is an `Evidence` node linked to the `Source` that provided it. Rules link to
the evidence they used (`supports` or `contradicts`), conflicting evidence is linked with `conflicts_with`,
and everything feeds the decision node. Any decision can answer "which sources influenced this?".

**Conflict detection.** Three kinds: `SOURCE_DISAGREEMENT` (two sources give different values beyond a 5%
tolerance), `DECISION_FLIPPING` (the disagreement would change a rule's pass or fail result) and
`STALE_EVIDENCE` (older than its allowed age). A decision-flipping conflict on a hard policy rule forces
`ESCALATE`.

**Confidence.** The product of five factors, each between 0 and 1: evidence quality (source reliability
and freshness), rule margin (distance from policy thresholds), decision margin (distance from the approval
threshold), conflict factor and completeness. The trace records every factor plus plain-language drivers
such as "25% of rule weight had missing evidence".

**Outcome feedback.** Outcomes arrive later. `APPROVE` predicts repayment and `REJECT` predicts default; a
wrong call becomes `FALSE_APPROVE` or `FALSE_REJECT`. `ESCALATE` makes no prediction and is not scored. The
calibration report shows accuracy, Brier score, expected calibration error and reliability bins.

**Error attribution.** For each wrong decision the engine is replayed with one factor changed (a rule
removed, a source dropped, the approval threshold moved by at most 0.15) to see whether the decision would
have come out right. Heuristics add near-threshold values, missing evidence, conflicts and stale data. Each
error gets a ranked list of causes with shares that sum to 1, or `IRREDUCIBLE_RISK` when nothing
explains it.

**Learning.** From recorded outcomes it learns a confidence calibrator (isotonic regression), rule weights
(logistic regression, blended 50/50 with the old weights) and small source-reliability adjustments. It also
produces a **policy review** report. **Hard policy rules are never changed automatically.**

---

## Results (synthetic data)

**Before learning, 300 simulated loans.** Accuracy 63.5% against a mean stated confidence of 68%, with 95
false rejects and 4 false approves. Attribution traced 60% of the false rejects mainly to rule R2 (DTI at
most 0.45) and 19% to R1 (credit score at least 600). For the 4 false approves, the optimistic applicant
form carried the most blame.

**After learning, on 1,000 cases never seen in training:**

| Metric | Before | After |
|---|---|---|
| Autonomous coverage | 90.4% | 54.5% |
| Accuracy on autonomous decisions | 61.6% | 88.6% |
| Brier score (lower is better) | 0.194 | 0.072 |
| Calibration error, ECE (lower is better) | 0.182 | 0.017 |
| False rejects | 329 | 46 |
| False approves | 18 | 16 |

How to read this: confidence became honest (ECE 0.182 to 0.017), and accuracy rose mainly because uncertain
cases are now **escalated to a human instead of decided**, which is why coverage fell. The model did not
become a better predictor; it learned when not to decide. False approvals barely changed.

---

## REST API

| Endpoint | Purpose |
|---|---|
| `POST /decide` | Evidence in, decision and full audit trace out (`?include_graph=true` for the graph) |
| `POST /outcome` | Record what happened; scores the prediction and attributes the error if wrong |
| `GET /trace/{case_id}` | Fetch any stored trace |
| `POST /learn` | Retrain from outcome-labelled traces; reports a held-out check when 200 or more cases exist |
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

Behaviours worth knowing:

- Audit traces are **never overwritten**: reusing a `case_id`, or recording a second outcome, returns `409`.
- `/learn` always retrains from the defaults, so repeated learning never compounds.
- If an outcome arrives after the engine was retrained, attribution is skipped with an explanatory note,
  because replaying the decision on a different engine would blame the wrong thing.
- Learned state is saved to `api_state.json` and restored on restart. Traces go to `api_traces/`
  (override with `TRUSTCHAIN_TRACES` and `TRUSTCHAIN_STATE`).

---

## Design principles

1. **Escalate instead of guessing** when evidence conflicts, is missing or is low-confidence.
2. **Policy is human-owned.** The system reports where hard rules look costly but never edits them.
3. **Audit trails are append-only.** Decisions are never overwritten.
4. **Learning is checked on unseen data**, never graded on what it trained on.
5. **Explanations come from replay**, not from a story written after the fact.

---

## Limitations

- **Synthetic data.** The simulator's hidden risk formula is mine. The percentages demonstrate that the
  mechanisms work, not how a real lender would perform. The simulator also has a low default rate (about
  13%), which makes the hard rules look strict.
- **Selection bias in real use.** A real lender rarely learns whether a rejected applicant would have
  repaid. The simulator can see this; a deployment would need a hold-out sample of near-threshold rejections
  or the policy-review numbers will be biased.
- **The engine is rule-based, not a neural model.** That is deliberate for transparency. Learning only
  adjusts weights, reliabilities and confidence, not the rules themselves.
- **Source-reliability learning is weak.** In the demo it rests on about 37 conflicts, so those updates are
  small and low-evidence.
- **Attribution is counterfactual, not causal proof.** It shows what would have flipped a decision, which
  is a strong signal but not certainty. Four false approvals is too few to draw conclusions from.
- **The confidence weights are reasonable starting points**, not derived constants. Calibration corrects
  their output, but only as well as the data allows.
- **Flagged rules are not necessarily wrong.** Applicants failing the DTI rule default at about 27% against
  13% overall, so the rule carries real signal. Whether to relax it depends on what a default costs versus
  what a good loan earns.
- **Prototype infrastructure.** File-based storage, no authentication, and a single process only (the
  engine and lock live in memory, so run one worker).

---

## Adapting it to another domain

1. Define your `Source` objects and their prior reliabilities in `build_demo_engine()`.
2. Define `Rule` objects: the field, the test, a weight, `hard=True` for policy constraints, and a
   `threshold` for margin-based confidence.
3. List the `required_fields` whose absence should escalate.
4. Define what an outcome is and how a decision maps to a prediction (`evaluate()` in `feedback.py`).
5. Replace `simulate.py` with real data, or keep it for testing.

## Roadmap

- Replace file storage with a database and add authentication and rate limiting.
- Learn from outcomes with proper handling of selection bias (hold-out sampling or reject inference).
- Support non-numeric rules and learned rule thresholds with human approval.
- Let the dashboard read the API's trace store directly.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Ahmad.
