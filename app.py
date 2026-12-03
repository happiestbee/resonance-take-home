"""Review queue for billing specialists. Run with:  streamlit run app.py

Shows what `python -m src.pipeline` produced: the rules engine's verdict for every unsubmitted claim
(authoritative) and, where it was run, Haiku 5.5's explanation and fix. The specialist approves,
overrides (with a reason) or holds each claim; decisions go to outputs/review_log.csv.
This app never calls the API, never edits a claim and never submits one.
"""
import json
from datetime import datetime

import pandas as pd
import streamlit as st

from src import pipeline
from src.loader import DATA_DIR, all_sections, load_policy_docs
from src.rules import FLAG_MESSAGES

st.set_page_config(page_title="Claims pre-submission assistant", layout="wide")

RISK_ICON = {"HIGH": "🔴 HIGH", "MEDIUM": "🟠 MEDIUM", "LOW": "🟢 LOW"}
DECISION_LABEL = {"approve": "✅ approved", "override": "✏️ overridden", "hold": "⏸ held"}
PAYER_NAME = {"PY01": "Northwind", "PY02": "Harbor", "PY03": "Summit"}


@st.cache_data(show_spinner=False)
def read_queue(path: str, mtime: float) -> list[dict]:
    return json.loads(open(path).read())


@st.cache_data(show_spinner=False)
def policy_texts() -> dict[str, str]:
    try:
        return {s.source_id: s.text for s in all_sections(load_policy_docs(DATA_DIR / "payers"))}
    except FileNotFoundError:
        return {}


def load_queue() -> list[dict]:
    path = pipeline.OUTPUT_DIR / "review_queue.json"
    if not path.exists():
        with st.spinner("Running the rules on the unsubmitted claims (no AI, $0)..."):
            pipeline.build_rules_outputs()
    return read_queue(str(path), path.stat().st_mtime)


def load_json(filename: str) -> dict | None:
    path = pipeline.OUTPUT_DIR / filename
    return json.loads(path.read_text()) if path.exists() else None


def load_metrics(name: str) -> dict | None:
    return load_json(f"metrics_{name}.json")


try:
    queue = load_queue()
except FileNotFoundError:
    st.error("No review queue yet, and the data pack was not found in data/. Put the data pack in data/ and run "
             "`python -m src.pipeline --limit 15`.")
    st.stop()

decisions = pipeline.latest_decisions(pipeline.OUTPUT_DIR)
by_id = {r["claim"]["claim_id"]: r for r in queue}


def queue_row(rec: dict) -> dict:
    c, v, t = rec["claim"], rec["verdict"], rec["triage"]
    d = decisions.get(c["claim_id"])
    return {"claim_id": c["claim_id"], "payer": PAYER_NAME[c["payer_id"]], "service": c["service_code"],
            "date_of_service": c["date_of_service"], "units": c["units"], "billed": float(c["billed_amount"]),
            "predicted": v["predicted_status"], "code": v["predicted_code"] or "—",
            "risk": pipeline.record_risk(rec), "needs_review": rec["needs_review"],
            "ai": t["source"] if t else "—",
            "decision": DECISION_LABEL[d["decision"]] if d else "", "priority": pipeline.priority_score(rec)}


table = pd.DataFrame([queue_row(r) for r in queue]).sort_values(
    ["priority", "claim_id"], ascending=[False, True]).reset_index(drop=True)

st.title("Pre-submission claims assistant")
st.caption("Advisory only: the rules engine predicts, a person decides. Nothing here edits or submits a claim.")
tab_queue, tab_eval = st.tabs(["Review queue", "How well does it work?"])

# ------------------------------------------------------------------------------------------------ queue
with tab_queue:
    denied = table[table["predicted"] == "denied"]
    k = st.columns(5)
    k[0].metric("Unsubmitted claims", len(table))
    k[1].metric("Predicted denials", len(denied), f"{len(denied) / len(table):.0%} of claims", delta_color="off")
    k[2].metric("$ at risk", f"${denied['billed'].sum():,.0f}")
    k[3].metric("Need a person", int(table["needs_review"].sum()))
    k[4].metric("Decided so far", int((table["decision"] != "").sum()))

    with st.sidebar:
        st.header("Filters")
        view = st.radio("Show", ["Needs review", "Predicted denials", "Ready to submit", "All claims"], key="view")
        payers = st.multiselect("Payer", sorted(table["payer"].unique()), key="payers")
        codes = st.multiselect("Predicted code", sorted(c for c in table["code"].unique() if c != "—"), key="codes")
        undecided = st.checkbox("Hide claims already decided", key="undecided")
        st.caption("Queue order: risk weight × billed dollars, highest first.")

    shown = table
    if view == "Needs review":
        shown = shown[shown["needs_review"]]
    elif view == "Predicted denials":
        shown = shown[shown["predicted"] == "denied"]
    elif view == "Ready to submit":
        shown = shown[~shown["needs_review"]]
    if payers:
        shown = shown[shown["payer"].isin(payers)]
    if codes:
        shown = shown[shown["code"].isin(codes)]
    if undecided:
        shown = shown[shown["decision"] == ""]

    if shown.empty:
        st.info("No claims match these filters.")
    else:
        display = shown.drop(columns=["priority"]).assign(risk=shown["risk"].map(RISK_ICON))
        st.dataframe(display, hide_index=True, width="stretch", height=300,
                     column_config={"billed": st.column_config.NumberColumn("billed $", format="$%.2f"),
                                    "needs_review": st.column_config.CheckboxColumn("needs review"),
                                    "ai": st.column_config.TextColumn("AI triage", help="llm = fresh call, cache = saved result, — = none")})

        label = {r.claim_id: f"{r.claim_id} · {r.code} · ${r.billed:,.2f}" for r in shown.itertuples()}
        pick = st.selectbox("Open a claim", list(shown["claim_id"]), key="claim_pick", format_func=label.__getitem__)
        rec = by_id[pick]
        c, v, t = rec["claim"], rec["verdict"], rec["triage"]
        st.divider()
        left, right = st.columns([2, 3])

        with left:
            st.subheader(f"Claim {pick}")
            st.table(pd.Series({
                "Payer": f"{PAYER_NAME[c['payer_id']]} ({c['payer_id']})", "Patient": c["patient_id"],
                "Service": c["service_code"], "Date of service": c["date_of_service"],
                "Submitted (planned)": c["submitted_date"], "Units": c["units"],
                "Billed": f"${float(c['billed_amount']):,.2f}", "Authorization": c["auth_id"] or "(none)",
                "Modifier": c["modifier"] or "(none)",
                "Frequency code": c["frequency_code"] + (f" (corrects {c['original_claim_id']})" if c["original_claim_id"] else ""),
            }, name="value").astype(str))

        with right:
            if v["predicted_status"] == "denied":
                st.error(f"Rules predict a **denial: {v['predicted_code']}**")
            else:
                st.success("Rules predict this claim will be **paid**")
            for flag in v["review_flags"]:
                st.warning(FLAG_MESSAGES.get(flag, flag.replace("_", " ")))
            for h in v["hits"]:
                with st.expander(f"{h['code']} · {h['rule']}" + ("  (inferred)" if h["inferred"] else ""),
                                 expanded=h["code"] == v["predicted_code"]):
                    st.write(h["evidence"])
                    st.caption(f"Policy: {h['policy_ref']}")
                    quote = policy_texts().get(h["policy_ref"])
                    if quote:
                        st.markdown("> " + quote.replace("\n", "\n> "))
            if len(v["hits"]) > 1:
                st.caption("The payer reports only one code per claim; the first hit above is the one it would report.")

            st.markdown("##### AI second reading (Haiku 5.5)")
            if t:
                tr = t["triage"]
                st.write(tr["predicted_denial_reason"])
                st.markdown(f"**Suggested fix:** {tr['suggested_fix']}")
                st.caption(f"Cites **{tr['cited_policy_source']}** · AI confidence {tr['confidence']:.2f} · risk {tr['risk_level']} · "
                           f"{t['source']}" + (f" · ${t['cost_usd']:.4f}" if t["source"] == "llm" else ""))
                quote = policy_texts().get(tr["cited_policy_source"])
                if quote:
                    with st.expander("Quoted policy"):
                        st.markdown("> " + quote.replace("\n", "\n> "))
                if t["source"] == "fallback":
                    st.info("The AI call failed, so this is the rules engine's own explanation"
                            + (f" (reason: {t['error']})" if t.get("error") else "") + ". It is retried on the next run.")
                if t["review_reasons"]:
                    st.warning("A person must look because: " + ", ".join(r.replace("_", " ") for r in t["review_reasons"]))
            else:
                st.info("Not triaged by the AI yet. `python -m src.pipeline --limit 20` adds explanations (about $0.01 per 20 claims).")

        st.divider()
        st.subheader("Your decision")
        prior = decisions.get(pick)
        if prior:
            st.caption(f"Last decision: **{prior['decision']}** at {prior['timestamp']}"
                       + (f" by {prior['reviewer']}" if prior["reviewer"] else "") + (f" — {prior['reason']}" if prior["reason"] else ""))
        reviewer = st.text_input("Your initials", key="reviewer")
        # Keyed per claim: a reason typed for one claim must never carry over to the next one opened.
        reason = st.text_area("Reason (required to override)", key=f"reason_{pick}", height=70)
        b = st.columns(3)
        ctx = dict(claim_id=pick, reviewer=reviewer, predicted_code=v["predicted_code"], triage_source=t["source"] if t else "")
        if b[0].button("✅ Approve recommendation", key="approve", help="You agree; you will apply the fix yourself."):
            pipeline.append_decision(pipeline.OUTPUT_DIR, decision="approve", reason=reason, **ctx)
            st.rerun()
        if b[1].button("✏️ Override", key="override", help="You disagree with the prediction. A reason is required."):
            if reason.strip():
                pipeline.append_decision(pipeline.OUTPUT_DIR, decision="override", reason=reason, **ctx)
                st.rerun()
            else:
                st.error("Please give a reason to override.")
        if b[2].button("⏸ Hold", key="hold", help="Not ready to decide; needs more information."):
            pipeline.append_decision(pipeline.OUTPUT_DIR, decision="hold", reason=reason, **ctx)
            st.rerun()

# ------------------------------------------------------------------------------------------------ evaluation
with tab_eval:
    st.subheader("Backtest on past claims with known outcomes")
    st.caption("Rules only, scored against what the payers actually did. 'Denied' is the positive class. Dev is where the "
               "payer-specific claim order was learned; eval is a held-out 30% scored once.")
    dev, ev = load_metrics("dev"), load_metrics("eval")
    if not (dev or ev):
        st.info("No backtest yet. Run `python -m src.evaluator --rules-only --split dev`.")
    else:
        rows = []
        for name, m in (("dev", dev), ("eval (held out)", ev)):
            if m:
                p = m["production"]
                rows.append({"split": name, "claims": p["claims"], "denied": p["denied"], "precision": p["precision"],
                             "recall": p["recall"], "recall ceiling": p["recall_ceiling"],
                             "false-positive rate": p["false_positive_rate"], "code accuracy": p["code_accuracy"],
                             "code accuracy (raw labels)": p["code_accuracy_raw"], "missed": p["fn"], "wrongly flagged": p["fp"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Why recall stops near 94%: about 5% of denials are coded D99 with remarks like 'contact payer' and no "
                   "visible cause, so nothing can predict them. Every other denial in the held-out set was caught.")
        shown_metrics = ev or dev
        which = "eval" if ev else "dev"
        c1, c2 = st.columns(2)
        c1.markdown(f"**By payer ({which})**")
        c1.dataframe(pd.DataFrame(shown_metrics["production"]["by_payer"]).T, width="stretch")
        c2.markdown(f"**By denial code ({which})**")
        c2.dataframe(pd.DataFrame(shown_metrics["production"]["by_code"]).T, width="stretch")
        st.warning("These are synthetic data whose outcomes follow rules like these, so treat the scores as an upper bound for "
                   "real payers, not a forecast. The Summit whole-hour rule is inferred, not published.")

    st.subheader("The AI second reading, checked against past claims")
    llm = load_json("llm_metrics_dev.json") or load_json("llm_metrics_eval.json")
    if not llm:
        st.info("No AI evaluation yet. Run `python -m src.evaluator --llm --split dev --limit 40` (about $0.02, cached).")
    else:
        n = llm["counts"]
        def frac(k: str) -> str:
            return f"{n[k]['hits']}/{n[k]['n']}" if n[k]["n"] else "—"
        st.caption(f"Haiku 5.5 on {llm['claims']} past flagged claims (stratified: bulletin-governed and multi-rule claims "
                   "first), scored against what the payer actually did. Small sample: read the counts, not just the rates.")
        st.dataframe(pd.DataFrame([
            {"check": "Returned a valid structured result", "result": frac("parsed_rate")},
            {"check": "Cited a real section of this payer's documents", "result": frac("citation_valid_rate")},
            {"check": "Cited the bulletin where a bulletin governs", "result": frac("bulletin_citation_rate")},
            {"check": "Agreed with the rules' denial code", "result": frac("agrees_with_rules_rate")},
            {"check": "AI's own code matched the payer", "result": frac("model_code_accuracy")},
            {"check": "Rules' code matched the payer (same claims)", "result": frac("rules_code_accuracy_same_claims")},
            {"check": "Sent to a person by the guards", "result": frac("review_rate")},
        ]), hide_index=True, width="stretch")
        right = [d["right"] for d in llm["disagreements"]]
        st.markdown(f"**When the AI disagreed with the rules ({len(right)} claims), the payer sided with the rules "
                    f"{right.count('rules')} times and with the AI {right.count('model')} times.** "
                    f"AI confidence averaged {llm['mean_confidence_when_model_right'] or '—'} when it was right and "
                    f"{llm['mean_confidence_when_model_wrong'] or '—'} when it was wrong. "
                    "This is why the rules decide and the AI only explains.")
    st.caption(f"Page loaded {datetime.now():%H:%M:%S}.")
