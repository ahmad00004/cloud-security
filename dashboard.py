"""TrustChain AI - audit dashboard.   Run:  streamlit run dashboard.py"""
import json
import random
import shutil

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trustchain import build_demo_engine
from feedback import TraceStore, record_outcome, calibration_report
from attribution import attribute_all, aggregate
from learning import train, evaluate_engine
from simulate import make_applicant, observe, sample_outcome

st.set_page_config(page_title="TrustChain AI", layout="wide")
TRACES = "traces"


# ---------------------------------------------------------------- data
def new_engine():
    e = build_demo_engine()
    e.max_age_days = {"credit_score": 90, "dti": 90}
    return e


def make_cases(seed, n):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a = make_applicant(rng)
        out.append({"case_id": f"s{seed}-{i}", "evidence": observe(rng, a), "actual": sample_outcome(rng, a)})
    return out


def generate_demo_data(n=300):
    shutil.rmtree(TRACES, ignore_errors=True)
    rng = random.Random(42)
    engine, store = new_engine(), TraceStore(TRACES)
    for i in range(n):
        a = make_applicant(rng)
        t = engine.decide(f"loan-{i:04d}", observe(rng, a))
        store.save(t)
        record_outcome(store, t["case_id"], sample_outcome(rng, a))
    attribute_all(store, engine)


@st.cache_data(show_spinner="Training on 1,500 simulated loans, testing on 1,000 unseen...")
def learning_comparison():
    train_cases, test_cases = make_cases(1, 1500), make_cases(2, 1000)
    before, after = new_engine(), new_engine()
    state = train(after, train_cases)
    return evaluate_engine(before, test_cases), evaluate_engine(after, test_cases), state


# ---------------------------------------------------------------- charts
EDGE_STYLE = {"provided_by": ("#9aa0a6", "dot"), "supports": ("#2e9d4f", "solid"), "contradicts": ("#d93025", "solid"),
              "conflicts_with": ("#f29900", "dash"), "used_by": ("#1a73e8", "solid")}
NODE_COLOR = {"source": "#7b61ff", "evidence": "#1a73e8", "rule": "#f29900", "decision": "#2e9d4f"}


def graph_figure(g):
    cols = {"source": 0, "evidence": 1, "rule": 2, "decision": 3}
    by_type = {}
    for n in g["nodes"]:
        by_type.setdefault(n["type"], []).append(n)
    pos = {}
    for t, nodes in by_type.items():
        for i, n in enumerate(nodes):
            pos[n["id"]] = (cols[t], 1 - (i + 0.5) / len(nodes))

    fig = go.Figure()
    for rel, (color, dash) in EDGE_STYLE.items():
        xs, ys = [], []
        for e in g["edges"]:
            if e["rel"] == rel and e["from"] in pos and e["to"] in pos:
                (x0, y0), (x1, y1) = pos[e["from"]], pos[e["to"]]
                xs += [x0, x1, None]
                ys += [y0, y1, None]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=rel, line=dict(color=color, dash=dash, width=2),
                                     hoverinfo="skip"))
    for t, nodes in by_type.items():
        def label(n):
            if t == "source":
                return f"{n['name']} ({n['reliability']:.2f})"
            if t == "evidence":
                return f"{n['field']}={n['value']}" + (" ⚠stale" if n.get("stale") else "")
            if t == "rule":
                return n["id"]
            return n["value"]
        fig.add_trace(go.Scatter(x=[pos[n["id"]][0] for n in nodes], y=[pos[n["id"]][1] for n in nodes],
                                 mode="markers+text", name=t, text=[label(n) for n in nodes],
                                 textposition="top center", marker=dict(size=18, color=NODE_COLOR[t])))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(visible=False, range=[-0.4, 3.4]),
                      yaxis=dict(visible=False, range=[-0.1, 1.1]), legend=dict(orientation="h", y=-0.05))
    return fig


def reliability_figure(before, after):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect calibration",
                             line=dict(color="#9aa0a6", dash="dash")))
    for name, rep, color in [("before learning", before, "#d93025"), ("after learning", after, "#2e9d4f")]:
        bins = rep["bins"]
        fig.add_trace(go.Scatter(x=[b["avg_confidence"] for b in bins], y=[b["accuracy"] for b in bins],
                                 mode="lines+markers", name=name, line=dict(color=color),
                                 text=[f"n={b['n']}" for b in bins]))
    fig.update_layout(height=420, xaxis_title="stated confidence", yaxis_title="actual accuracy",
                      xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]), margin=dict(t=10))
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("TrustChain AI")
st.sidebar.caption("Self-auditing decision engine")
if st.sidebar.button("Generate demo data (300 simulated loans)"):
    with st.spinner("Deciding, recording outcomes, attributing errors..."):
        generate_demo_data()
    st.sidebar.success("Done")

store = TraceStore(TRACES)
traces = store.all()
st.sidebar.write(f"**{len(traces)}** traces in `{TRACES}/`")

st.title("TrustChain AI: audit dashboard")
if not traces:
    st.info("No traces yet. Click **Generate demo data** in the sidebar.")
    st.stop()

tab_over, tab_trace, tab_cal, tab_attr = st.tabs(["Overview", "Trace viewer", "Learning & calibration", "Error attribution"])

# ---------------------------------------------------------------- overview
with tab_over:
    rep = calibration_report(traces)
    c = st.columns(5)
    c[0].metric("Decisions", rep["total_traces"])
    c[1].metric("Scored", rep["scored"], help="ESCALATE decisions are not scored")
    c[2].metric("Accuracy", f"{rep.get('accuracy', 0):.1%}")
    c[3].metric("Brier score", rep.get("brier", "-"), help="lower is better")
    c[4].metric("Calibration error (ECE)", rep.get("ece", "-"), help="0 = confidence matches accuracy")
    left, right = st.columns(2)
    mix = pd.Series([t["decision"] for t in traces]).value_counts()
    left.subheader("Decision mix")
    left.bar_chart(mix)
    right.subheader("Errors")
    if rep["error_counts"]:
        right.bar_chart(pd.Series(rep["error_counts"]))
    else:
        right.write("No errors recorded.")
    st.subheader("Confidence bins (is the system's confidence honest?)")
    st.dataframe(pd.DataFrame(rep["bins"]), hide_index=True)

# ---------------------------------------------------------------- trace viewer
with tab_trace:
    flt = st.radio("Show", ["All", "Wrong decisions", "Escalated", "Has conflicts"], horizontal=True)
    pick = {"All": lambda t: True,
            "Wrong decisions": lambda t: bool(t.get("outcome")) and t["outcome"]["correct"] is False,
            "Escalated": lambda t: t["decision"] == "ESCALATE",
            "Has conflicts": lambda t: bool(t["conflicting_evidence"])}[flt]
    ids = [t["case_id"] for t in traces if pick(t)]
    if not ids:
        st.warning("No traces match this filter.")
    else:
        t = store.load(st.selectbox(f"Case ({len(ids)} match)", ids))
        u, o = t["uncertainty"], t.get("outcome")
        m = st.columns(4)
        m[0].metric("Decision", t["decision"])
        m[1].metric("Confidence", f"{t['confidence']:.0%}", u["label"])
        m[2].metric("Actual outcome", o["actual"] if o else "pending")
        m[3].metric("Prediction", "n/a (escalated)" if o and not o["scored"] else
                    ("correct" if o and o["correct"] else "WRONG" if o else "pending"))
        st.write(f"**Reason:** {t['reason']}")

        a, b = st.columns(2)
        a.subheader("Why this confidence?")
        a.bar_chart(pd.Series(u["factors"]))
        for d in u["drivers"] or ["No penalties applied."]:
            a.write(f"- {d}")
        b.subheader("Evidence and provenance")
        b.dataframe(pd.DataFrame(t["evidence_used"]), hide_index=True)
        b.subheader("Policy constraints")
        b.dataframe(pd.DataFrame(t["policy_constraints"]), hide_index=True)
        if t["missing_information"]:
            b.warning(f"Missing information: {t['missing_information']}")

        st.subheader("Reasoning path")
        st.dataframe(pd.DataFrame(t["reasoning_path"]), hide_index=True)
        if t["conflicting_evidence"]:
            st.subheader("Conflicting evidence")
            st.dataframe(pd.DataFrame(t["conflicting_evidence"]).astype(str), hide_index=True)
        if t.get("error_attribution"):
            ea = t["error_attribution"]
            st.subheader(f"Error attribution ({ea['error_type']}, needed {ea['needed_decision']})")
            st.dataframe(pd.DataFrame(ea["causes"])[["cause", "target", "share", "how"]], hide_index=True)
        st.subheader("Evidence graph")
        st.plotly_chart(graph_figure(t["graph"]))
        with st.expander("Raw machine-readable trace (JSON)"):
            st.json(t)
        st.download_button("Download trace JSON", json.dumps(t, indent=2), file_name=f"{t['case_id']}.json")

# ---------------------------------------------------------------- learning
with tab_cal:
    st.write("Trains a fresh engine on 1,500 simulated loans with known outcomes, then compares it with the "
             "untrained engine on **1,000 unseen** loans.")
    b, a, state = learning_comparison()
    st.plotly_chart(reliability_figure(b, a))
    rows = [("Autonomous coverage", b["coverage"], a["coverage"]), ("Accuracy (autonomous)", b["accuracy"], a["accuracy"]),
            ("Brier score (lower is better)", b["brier"], a["brier"]), ("ECE (lower is better)", b["ece"], a["ece"]),
            ("False rejects", b["error_counts"].get("FALSE_REJECT", 0), a["error_counts"].get("FALSE_REJECT", 0)),
            ("False approves", b["error_counts"].get("FALSE_APPROVE", 0), a["error_counts"].get("FALSE_APPROVE", 0))]
    st.dataframe(pd.DataFrame(rows, columns=["metric", "before", "after"]), hide_index=True)
    st.caption("Accuracy rises because uncertain cases are escalated to a human instead of decided: coverage drops.")
    l, r = st.columns(2)
    l.subheader("Learned rule weights")
    l.json(state["rule_weights"])
    r.subheader("Learned source reliability")
    r.json(state["source_reliability"])
    st.subheader("Policy review (report only; never applied automatically)")
    for p in state["policy_review"]:
        st.write(f"**{p['rule']}** {p['description']}: {p['applicants_failing']} applicants failed it and "
                 f"{p['repay_rate_when_failed']:.0%} repaid (overall {p['overall_repay_rate']:.0%}). "
                 f"{'**Recommend human review.**' if p['recommend_review'] else ''}")

# ---------------------------------------------------------------- attribution
with tab_attr:
    atts = [{"case_id": t["case_id"], **t["error_attribution"]} for t in traces if t.get("error_attribution")]
    if not atts:
        st.info("No error attributions yet. Generate demo data from the sidebar.")
    else:
        agg = aggregate(atts)
        for err, d in agg.items():
            st.subheader(f"{err} ({d['n']} cases)")
            x, y = st.columns(2)
            x.write("Most frequent primary cause")
            x.dataframe(pd.DataFrame({"cause": list(d["primary"]), "cases": list(d["primary"].values())}), hide_index=True)
            y.write("Average share of blame")
            y.bar_chart(pd.Series(dict(list(d["mean_share"].items())[:8])))