"""TrustChain AI - Step 5: error attribution via counterfactual replay.

For each wrong decision, re-run the engine with one factor changed (a rule removed, a source
dropped, the threshold moved) and see whether the decision would have been correct. Heuristic
checks cover near-threshold values, missing evidence, conflicts and stale data.
"""
from __future__ import annotations
import copy
from trustchain import Evidence

THRESHOLD_SHIFT = 0.15     # largest approve-threshold change considered a plausible fix
EXPLAINED = 0.5            # a cause scoring below this is not a convincing explanation on its own
NEAR_THRESHOLD = 0.05      # within 5% of a policy threshold = inside plausible measurement noise


def _redecide(engine, trace, drop_rule=None, drop_source=None, threshold=None) -> str:
    eng = copy.copy(engine)                       # never mutate the live engine
    if drop_rule:
        eng.rules = [r for r in engine.rules if r.id != drop_rule]
    if threshold is not None:
        eng.threshold = threshold
    evidence = [Evidence(**d) for d in trace["inputs"] if d["source_id"] != drop_source]
    return eng.decide(trace["case_id"] + "#cf", evidence)["decision"]


def attribute_trace(trace: dict, engine) -> dict | None:
    out = trace.get("outcome")
    if not out or not out["scored"] or out["correct"]:
        return None
    if "inputs" not in trace:
        return None
    err = out["error_type"]
    needed = "APPROVE" if out["actual"] == "REPAID" else "REJECT"
    raw: dict[str, dict] = {}

    def add(cause, target, score, how):
        if score > 0:
            raw[f"{cause}:{target}"] = {"cause": cause, "target": target, "score": round(score, 3), "how": how}

    # 1. Rule ablation
    label = "RULE_TOO_STRICT" if err == "FALSE_REJECT" else "RULE_TOO_LENIENT"
    for r in engine.rules:
        new = _redecide(engine, trace, drop_rule=r.id)
        if new == needed:
            add(label, r.id, 1.0, f"without {r.id} ({r.description}) the decision becomes {new}")

    # 2. Source ablation (blame scaled by how unreliable the source is)
    for sid in {d["source_id"] for d in trace["inputs"]}:
        new = _redecide(engine, trace, drop_source=sid)
        rel = engine.sources[sid].reliability
        credit = 1.0 if new == needed else 0.5 if new == "ESCALATE" else 0.0
        add("SOURCE_MISLEADING", engine.sources[sid].name, credit * min(1.0, 2 * (1 - rel)),
            f"without {engine.sources[sid].name} evidence the decision becomes {new}")

    # 3. Approval threshold
    # Only a modest shift counts: an extreme move "fixes" everything and explains nothing.
    shift = -THRESHOLD_SHIFT if err == "FALSE_REJECT" else THRESHOLD_SHIFT
    new = _redecide(engine, trace, threshold=engine.threshold + shift)
    if new == needed:
        add("APPROVE_THRESHOLD", "global", 0.7,
            f"moving the approve threshold by {shift:+.2f} would give {new}")

    # 4. Values inside the noise band of a threshold (on the side that caused the error)
    want_passed = (err == "FALSE_APPROVE")
    rules = {r.id: r for r in engine.rules}
    for step in trace["reasoning_path"]:
        r = rules.get(step["rule"])
        if r and r.threshold and "passed" in step and step["passed"] == want_passed:
            rel = abs(step["value"] - r.threshold) / abs(r.threshold)
            if rel < NEAR_THRESHOLD:
                add("NEAR_THRESHOLD", r.id, 0.6 * (1 - rel / NEAR_THRESHOLD),
                    f"{r.field}={step['value']} is {rel:.1%} from threshold {r.threshold}")

    # 5. Data-quality signals already in the trace
    if trace["missing_information"]:
        comp = trace["uncertainty"]["factors"]["completeness"]
        add("MISSING_EVIDENCE", ",".join(trace["missing_information"]), 1 - comp,
            f"required evidence was missing: {trace['missing_information']}")
    conf = [c for c in trace["conflicting_evidence"] if c["type"] != "STALE_EVIDENCE"]
    if conf:
        add("UNRESOLVED_CONFLICT", conf[0]["field"], 0.8 * max(c["severity"] for c in conf),
            f"{len(conf)} conflict(s) were present")
    stale = [c for c in trace["conflicting_evidence"] if c["type"] == "STALE_EVIDENCE"]
    if stale:
        add("STALE_EVIDENCE", stale[0]["field"], max(c["severity"] for c in stale), "evidence was past its allowed age")

    # 6. Nothing explains it -> bad luck / irreducible uncertainty
    top = max((v["score"] for v in raw.values()), default=0.0)
    if top < EXPLAINED:
        add("IRREDUCIBLE_RISK", "outcome", 1.0 - top, "no single factor explains the miss; outcome was inherently uncertain")

    total = sum(v["score"] for v in raw.values())
    causes = sorted(({**v, "share": round(v["score"] / total, 3)} for v in raw.values()),
                    key=lambda c: -c["share"])
    return {"error_type": err, "needed_decision": needed,
            "primary_cause": f"{causes[0]['cause']}:{causes[0]['target']}",
            "causes": causes, "method": "counterfactual replay + heuristics"}


def attribute_all(store, engine) -> list[dict]:
    """Attribute every wrong decision in the store and write the result back into each trace."""
    results = []
    for trace in store.all():
        a = attribute_trace(trace, engine)
        if a:
            trace["error_attribution"] = a
            store.save(trace)
            results.append({"case_id": trace["case_id"], **a})
    return results


def aggregate(attributions: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for a in attributions:
        d = out.setdefault(a["error_type"], {"n": 0, "primary": {}, "mean_share": {}})
        d["n"] += 1
        d["primary"][a["primary_cause"]] = d["primary"].get(a["primary_cause"], 0) + 1
        for c in a["causes"]:
            k = f"{c['cause']}:{c['target']}"
            d["mean_share"][k] = d["mean_share"].get(k, 0.0) + c["share"]
    for d in out.values():
        d["primary"] = dict(sorted(d["primary"].items(), key=lambda kv: -kv[1]))
        d["mean_share"] = {k: round(v / d["n"], 3) for k, v in sorted(d["mean_share"].items(), key=lambda kv: -kv[1])}
    return out


def format_aggregate(agg: dict, top: int = 5) -> str:
    lines = []
    for err, d in agg.items():
        lines.append(f"\n{err}  ({d['n']} cases)")
        lines.append("  most frequent primary cause:")
        for k, n in list(d["primary"].items())[:top]:
            lines.append(f"    {k:<38}{n:>4}  ({n / d['n']:.0%})")
        lines.append("  average share of blame:")
        for k, v in list(d["mean_share"].items())[:top]:
            lines.append(f"    {k:<38}{v:>6.1%}")
    return "\n".join(lines)
