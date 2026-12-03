"""Review queue for billing specialists. Run with:  streamlit run app.py

Shows what `python -m src.pipeline` produced: the rules engine's verdict for every unsubmitted claim
(authoritative) and, where it was run, Haiku 5.5's explanation and fix. The specialist approves,
overrides (with a reason) or holds each claim; decisions go to outputs/review_log.csv.
This app never calls the API, never edits a claim and never submits one.
"""
import html
import json
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from src import pipeline
from src.loader import DATA_DIR, all_sections, load_policy_docs
from src.rules import FLAG_MESSAGES

st.set_page_config(page_title="Claims pre-submission assistant", page_icon="🩺", layout="wide")

# --- presentation ---------------------------------------------------------------------------------------

PAYER_NAME = {"PY01": "Northwind", "PY02": "Harbor", "PY03": "Summit"}
RISK_LABEL = {"HIGH": "🔴 High", "MEDIUM": "🟠 Medium", "LOW": "🟢 Low"}
DECISION_LABEL = {"approve": "✅ Approved", "override": "✏️ Overridden", "hold": "⏸ Held"}
# Short names for the payer denial codes (data/denial_codes.md has the full wording).
CODE_NAME = {"D01": "No verified EVV", "D02": "Authorization used up", "D03": "Filed too late", "D04": "Wrong modifier",
             "D05": "Duplicate claim", "D06": "Daily unit cap", "D07": "No authorization", "D08": "Authorization mismatch",
             "D09": "Units exceed EVV time", "D10": "Payer contract rule", "D99": "Other / manual review"}
# Why a claim is in front of a person. The AI's own "please review" is left out: it asks on most claims.
FLAG_SHORT = {"inferred_rule": "Inferred rule", "corrected_claim": "Corrected claim", "pending_evv": "EVV pending",
              "untested_precedence": "Code order untested"}
AI_SHORT = {"code_disagrees_with_rules": "AI disagrees", "low_confidence": "Low AI confidence",
            "invalid_citation": "Bad AI citation", "llm_unavailable": "AI call failed"}

# Chart colors: categorical slots 1 and 2 of the validated palette (.streamlit/config.toml); ink stays neutral.
BLUE, ORANGE, INK, INK_2 = "#257de0", "#f47230", "#191919", "#666666"

st.markdown("""<style>
table.facts {border-collapse: collapse; width: 100%; font-size: 0.92rem; margin: 0;}
table.facts td {padding: 0.3rem 0.4rem; border: none; border-bottom: 1px solid #eef0f3; vertical-align: top;}
table.facts tr:last-child td {border-bottom: none;}
table.facts td:first-child {color: #666666; width: 44%;}
</style>""", unsafe_allow_html=True)


def facts_table(rows: list[tuple[str, object]]) -> str:
    """A compact two-column key/value table (escaped: values come from data files)."""
    body = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>" for k, v in rows)
    return f'<table class="facts">{body}</table>'


def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x:.{digits}%}"


def ranked_bars(df: pd.DataFrame, label: str, value: str, text: str, tooltip: list) -> alt.LayerChart:
    """One series, ranked largest first, value printed at each bar's tip (so no value axis is needed)."""
    top = float(df[value].max() or 1)
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=alt.EncodingSortField(field=value, order="descending"), title=None,
                axis=alt.Axis(ticks=False, domain=False, labelLimit=220, labelPadding=8, labelColor=INK, labelFontSize=12)),
        x=alt.X(f"{value}:Q", title=None, axis=None, scale=alt.Scale(domain=[0, top * 1.75])),
        tooltip=tooltip)
    bars = base.mark_bar(color=BLUE, size=16, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", baseline="middle", dx=6, color=INK, fontSize=12).encode(text=f"{text}:N")
    return (bars + labels).properties(height=alt.Step(26))


# --- data -----------------------------------------------------------------------------------------------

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


def why_a_person(rec: dict) -> list[str]:
    v, t = rec["verdict"], rec["triage"]
    why = ["Predicted denial"] if v["predicted_status"] == "denied" else []
    why += [FLAG_SHORT.get(f, f.replace("_", " ")) for f in v["review_flags"]]
    why += [AI_SHORT[r] for r in (t["review_reasons"] if t else []) if r in AI_SHORT]
    return why


def queue_row(rec: dict) -> dict:
    c, v, t = rec["claim"], rec["verdict"], rec["triage"]
    d = decisions.get(c["claim_id"])
    code = v["predicted_code"]
    return {"claim_id": c["claim_id"], "payer": PAYER_NAME[c["payer_id"]], "service": c["service_code"],
            "date_of_service": c["date_of_service"], "units": int(c["units"]), "billed": float(c["billed_amount"]),
            "status": v["predicted_status"], "code": code or "—",
            "prediction": f"{code} · {CODE_NAME.get(code, code)}" if code else "Paid",
            "payer_service": f"{PAYER_NAME[c['payer_id']]} · {c['service_code']}",
            "risk": pipeline.record_risk(rec), "needs_review": rec["needs_review"],
            "also": ", ".join(w for w in why_a_person(rec) if w != "Predicted denial"),
            "ai": ("!" if t["source"] == "fallback" else "✓") if t else "—",
            "decision": DECISION_LABEL[d["decision"]] if d else "", "priority": pipeline.priority_score(rec)}


table = pd.DataFrame([queue_row(r) for r in queue]).sort_values(
    ["priority", "claim_id"], ascending=[False, True]).reset_index(drop=True)

# --- page -----------------------------------------------------------------------------------------------

st.title("Pre-submission claims assistant")
st.caption("Advisory only: the rules engine predicts, a person decides. Nothing here edits or submits a claim.")
tab_queue, tab_eval = st.tabs(["Review queue", "How well does it work?"])

# ------------------------------------------------------------------------------------------------ queue
with tab_queue:
    denied = table[table["status"] == "denied"]
    review = table[table["needs_review"]]
    billed_total, at_risk = table["billed"].sum(), denied["billed"].sum()
    with_ai = int((review["ai"] == "✓").sum())
    decided = int((table["decision"] != "").sum())
    k = st.columns(5)
    k[0].metric("Unsubmitted claims", len(table), f"${billed_total:,.0f} billed", delta_color="off", delta_arrow="off",
                border=True)
    k[1].metric("Predicted denials", len(denied), f"{len(denied) / len(table):.0%} of claims", delta_color="off",
                delta_arrow="off", border=True)
    k[2].metric("$ at risk", f"${at_risk:,.0f}", f"{at_risk / billed_total:.0%} of billed dollars" if billed_total else None,
                delta_color="off", delta_arrow="off", border=True)
    k[3].metric("Need a person", len(review), f"{with_ai} with AI notes", delta_color="off",
                delta_arrow="off", border=True, help="Every claim with a predicted denial or a review flag. "
                                                     "'AI notes' = Haiku's explanation and suggested fix are ready.")
    k[4].metric("Decided so far", decided, f"{decided / len(review):.0%} of the review queue" if len(review) else None,
                delta_color="off", delta_arrow="off", border=True)

    with st.expander("Batch overview: where the money is, and why claims need a person", expanded=True):
        o1, o2 = st.columns(2, gap="large")
        with o1:
            st.markdown("**$ at risk by predicted denial reason**")
            if denied.empty:
                st.caption("No denials predicted.")
            else:
                money = (denied.groupby("prediction").agg(dollars=("billed", "sum"), claims=("claim_id", "size"))
                         .reset_index())
                money["label"] = money.apply(lambda r: f"${r.dollars:,.0f} · {r.claims} claims", axis=1)
                st.altair_chart(ranked_bars(money, "prediction", "dollars", "label",
                                            [alt.Tooltip("prediction:N", title="Reason"),
                                             alt.Tooltip("dollars:Q", title="$ at risk", format="$,.0f"),
                                             alt.Tooltip("claims:Q", title="Claims")]), width="stretch")
        with o2:
            st.markdown("**Why claims are in front of a person**")
            reasons = pd.Series([w for r in queue if r["needs_review"] for w in why_a_person(r)], dtype=str)
            if reasons.empty:
                st.caption("Nothing needs a person.")
            else:
                why = reasons.value_counts().rename_axis("reason").reset_index(name="claims")
                why["label"] = why["claims"].map(lambda n: f"{n} claims")
                st.altair_chart(ranked_bars(why, "reason", "claims", "label",
                                            [alt.Tooltip("reason:N", title="Reason"),
                                             alt.Tooltip("claims:Q", title="Claims")]), width="stretch")
                st.caption("A claim can have several reasons. The AI's own request for review is not counted: it asks "
                           "on most claims, so the code-side checks decide instead.")

    with st.sidebar:
        st.markdown("### Filter the queue")
        view = st.radio("Show", ["Needs review", "Predicted denials", "Ready to submit", "All claims"], key="view")
        payers = st.multiselect("Payer", sorted(table["payer"].unique()), key="payers")
        codes = st.multiselect("Predicted code", sorted(c for c in table["code"].unique() if c != "—"), key="codes",
                               format_func=lambda c: f"{c} · {CODE_NAME.get(c, c)}")
        undecided = st.checkbox("Hide claims already decided", key="undecided")
        st.divider()
        st.markdown("**How to read it**")
        st.caption("🔴 **High**: the rules predict a denial.  \n🟠 **Medium**: predicted paid, but something needs a "
                   "check.  \n🟢 **Low**: nothing found.  \n\nThe queue is ordered by risk × billed dollars. The rules "
                   "make the prediction; the AI explains it and suggests a fix; you approve, override or hold.")

    shown = table
    if view == "Needs review":
        shown = shown[shown["needs_review"]]
    elif view == "Predicted denials":
        shown = shown[shown["status"] == "denied"]
    elif view == "Ready to submit":
        shown = shown[~shown["needs_review"]]
    if payers:
        shown = shown[shown["payer"].isin(payers)]
    if codes:
        shown = shown[shown["code"].isin(codes)]
    if undecided:
        shown = shown[shown["decision"] == ""]

    st.subheader("Review queue")
    st.caption(f"Showing {len(shown)} of {len(table)} claims · highest risk × billed dollars first")
    if shown.empty:
        st.info("No claims match these filters.")
    else:
        cols = ["claim_id", "payer_service", "date_of_service", "units", "billed", "prediction", "risk", "also",
                "decision"]
        st.dataframe(shown[cols].assign(risk=shown["risk"].map(RISK_LABEL)), hide_index=True, width="stretch",
                     height=320,
                     column_config={
                         "claim_id": st.column_config.TextColumn("Claim", width=72),
                         "payer_service": st.column_config.TextColumn("Payer · service", width=118),
                         "date_of_service": st.column_config.TextColumn("Service date", width=92),
                         "units": st.column_config.NumberColumn("Units", width=52),
                         "billed": st.column_config.NumberColumn("Billed", format="$%.2f", width=72),
                         "prediction": st.column_config.TextColumn("Prediction", width=172),
                         "risk": st.column_config.TextColumn("Risk", width=72),
                         "also": st.column_config.TextColumn(
                             "Also check", width=220,
                             help="Reasons for a person to look beyond the predicted denial itself"),
                         "decision": st.column_config.TextColumn("Decision", width=100)})

        label = {r.claim_id: f"{r.claim_id} · {r.code} · ${r.billed:,.2f}" for r in shown.itertuples()}
        pick = st.selectbox("Open a claim", list(shown["claim_id"]), key="claim_pick", format_func=label.__getitem__)
        rec = by_id[pick]
        c, v, t = rec["claim"], rec["verdict"], rec["triage"]
        code, hits = v["predicted_code"], v["hits"]

        # --- the claim ------------------------------------------------------------------------------------
        st.divider()
        h1, h2 = st.columns([4, 1], vertical_alignment="bottom")
        h1.subheader(f"Claim {pick}")
        h1.caption(f"{PAYER_NAME[c['payer_id']]} ({c['payer_id']}) · {c['service_code']} · date of service "
                   f"{c['date_of_service']} · {c['units']} units · ${float(c['billed_amount']):,.2f}")
        with h2:
            st.badge(RISK_LABEL[pipeline.record_risk(rec)] + " risk",
                     color={"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}[pipeline.record_risk(rec)])
        if v["predicted_status"] == "denied":
            st.error(f"**Predicted denial: {code}** · {CODE_NAME.get(code, code)}"
                     + (f". {len(hits)} rules fired; the payer reports one code per claim." if len(hits) > 1 else ""),
                     icon="⛔")
        else:
            st.success("**Predicted paid**: no rule fired.", icon="✅")
        for flag in v["review_flags"]:
            st.warning(FLAG_MESSAGES.get(flag, flag.replace("_", " ")), icon="⚠️")

        left, right = st.columns([2, 3], gap="large")
        with left:
            with st.container(border=True):
                st.markdown("**The claim**")
                st.markdown(facts_table([
                    ("Payer", f"{PAYER_NAME[c['payer_id']]} ({c['payer_id']})"), ("Patient", c["patient_id"]),
                    ("Service", c["service_code"]), ("Date of service", c["date_of_service"]),
                    ("Submitted (planned)", c["submitted_date"]), ("Units billed", c["units"]),
                    ("Billed", f"${float(c['billed_amount']):,.2f}"), ("Authorization", c["auth_id"] or "(none)"),
                    ("Modifier", c["modifier"] or "(none)"),
                    ("Frequency code", c["frequency_code"] + (f" (corrects {c['original_claim_id']})"
                                                              if c["original_claim_id"] else ""))]),
                    unsafe_allow_html=True)
            facts = rec.get("facts")
            if facts:
                with st.container(border=True):
                    st.markdown("**Evidence on file**")
                    rows: list[tuple[str, object]] = []
                    evv = facts["evv"]
                    if evv:
                        rows += [("EVV visits", evv["visits"] if evv["visits"] is not None else "—"),
                                 ("Visit status", evv["statuses"]),
                                 ("Verified time", f"{evv['verified_minutes']} minutes"),
                                 ("Units that time supports", f"{evv['units_supported']} ({evv['rounding']})"),
                                 ("Units billed", c["units"])]
                    else:
                        rows.append(("EVV", "No visit on file for this patient, service and day"))
                    a = facts["authorization"]
                    if a:
                        rows += [("Authorization", f"{a['auth_id']} · {a['patient_id']} · {a['service_code']}"),
                                 ("Valid", f"{a['start_date']} to {a['end_date']}"),
                                 ("Units authorized", a["units_authorized"])]
                    else:
                        rows.append(("Authorization", f"{c['auth_id']} not on file" if c["auth_id"]
                                     else "None on the claim"))
                    st.markdown(facts_table(rows), unsafe_allow_html=True)
                    st.caption("The same facts the rules and the AI were given.")

        with right:
            if hits:
                st.markdown("**Why the payer would deny it**")
                for h in hits:
                    with st.container(border=True):
                        tag = ":red-badge[Reported code]" if h["code"] == code else ":gray-badge[Also fails]"
                        st.markdown(f"{tag}{' :orange-badge[Inferred rule]' if h['inferred'] else ''} "
                                    f"**{h['code']} · {h['rule']}**")
                        st.markdown(h["evidence"])
                        st.caption(f"Policy: {h['policy_ref']}")
                        quote = policy_texts().get(h["policy_ref"])
                        if quote:
                            with st.expander("Quoted policy"):
                                st.markdown("> " + quote.replace("\n", "\n> "))

            with st.container(border=True):
                tr = t["triage"] if t else None
                disagrees = bool(tr) and t["source"] != "fallback" and tr["predicted_denial_code"] != (code or "NONE")
                st.markdown("**AI second reading** · Claude Haiku 5.5 · advisory"
                            + (f" :orange-badge[Reads it as {tr['predicted_denial_code'].replace('NONE', 'payable')}, "
                               f"not {code or 'payable'}]" if disagrees else ""))
                if t:
                    st.markdown(f"**Suggested fix:** {tr['suggested_fix']}")
                    st.markdown(tr["predicted_denial_reason"])
                    a1, a2 = st.columns([3, 2], vertical_alignment="center")
                    a1.caption(f"Cites **{tr['cited_policy_source']}** · reads it as "
                               f"{tr['predicted_denial_code'].replace('NONE', 'payable')} · risk {tr['risk_level'].lower()}"
                               + (f" · ${t['cost_usd']:.4f}" if t["source"] == "llm" else ""))
                    a2.progress(float(tr["confidence"]), text=f"AI confidence {tr['confidence']:.2f}")
                    quote = policy_texts().get(tr["cited_policy_source"])
                    if quote:
                        with st.expander("Quoted policy"):
                            st.markdown("> " + quote.replace("\n", "\n> "))
                    if t["source"] == "fallback":
                        st.info("The AI call failed, so this is the rules engine's own explanation"
                                + (f" (reason: {t['error']})" if t.get("error") else "") + ". It is retried on the next run.")
                    if t["review_reasons"]:
                        st.warning("A person must look because: "
                                   + ", ".join(r.replace("rule_flag:", "").replace("_", " ") for r in t["review_reasons"]))
                else:
                    st.info("Not triaged by the AI yet. `python -m src.pipeline --limit 20` adds explanations "
                            "(about $0.01 per 20 claims).")

        # --- the decision ---------------------------------------------------------------------------------
        with st.container(border=True):
            st.markdown("**Your decision**")
            prior = decisions.get(pick)
            if prior:
                st.caption(f"Last decision: **{prior['decision']}** at {prior['timestamp']}"
                           + (f" by {prior['reviewer']}" if prior["reviewer"] else "")
                           + (f" — {prior['reason']}" if prior["reason"] else ""))
            d1, d2 = st.columns([1, 3])
            reviewer = d1.text_input("Your initials", key="reviewer")
            # Keyed per claim: a reason typed for one claim must never carry over to the next one opened.
            reason = d2.text_area("Reason (required to override)", key=f"reason_{pick}", height=68)
            b = st.columns([1, 1, 1, 2])
            ctx = dict(claim_id=pick, reviewer=reviewer, predicted_code=code, triage_source=t["source"] if t else "")
            if b[0].button("✅ Approve", key="approve", width="stretch",
                           help="You agree with the prediction; you will apply the fix yourself."):
                pipeline.append_decision(pipeline.OUTPUT_DIR, decision="approve", reason=reason, **ctx)
                st.rerun()
            if b[1].button("✏️ Override", key="override", width="stretch",
                           help="You disagree with the prediction. A reason is required."):
                if reason.strip():
                    pipeline.append_decision(pipeline.OUTPUT_DIR, decision="override", reason=reason, **ctx)
                    st.rerun()
                else:
                    st.error("Please give a reason to override.")
            if b[2].button("⏸ Hold", key="hold", width="stretch", help="Not ready to decide; needs more information."):
                pipeline.append_decision(pipeline.OUTPUT_DIR, decision="hold", reason=reason, **ctx)
                st.rerun()
            b[3].caption("Decisions are only logged to outputs/review_log.csv. Nothing is submitted or edited.")

# ------------------------------------------------------------------------------------------------ evaluation
with tab_eval:
    st.subheader("Rules backtest on past claims with known outcomes")
    st.caption("Rules only, scored against what the payers actually did. 'Denied' is the positive class. Dev is where "
               "the payer-specific claim order was learned; eval is a held-out 30% scored once.")
    dev, ev = load_metrics("dev"), load_metrics("eval")
    if not (dev or ev):
        st.info("No backtest yet. Run `python -m src.evaluator --rules-only --split dev`.")
    else:
        which = "eval (held out)" if ev else "dev"
        p = (ev or dev)["production"]
        k = st.columns(4)
        k[0].metric("Precision", pct(p["precision"]), "target ≥ 95%", delta_color="off", delta_arrow="off", border=True,
                    help="Of the claims the rules flag as denials, the share the payer really denied.")
        k[1].metric("Recall", pct(p["recall"]), f"ceiling {pct(p['recall_ceiling'])}", delta_color="off",
                    delta_arrow="off", border=True,
                    help="Of the claims the payer denied, the share the rules flagged. The ceiling excludes opaque D99s.")
        k[2].metric("False-positive rate", pct(p["false_positive_rate"]), "target ≤ 2%", delta_color="off",
                    delta_arrow="off", border=True, help="Paid claims wrongly flagged: each one delays good cash.")
        k[3].metric("Code accuracy", pct(p["code_accuracy"]), f"{pct(p['code_accuracy_raw'])} on raw labels",
                    delta_color="off", delta_arrow="off", border=True,
                    help="Of the denials caught, the share with the payer's exact code (normalized labels).")
        st.caption(f"Tiles show the {which} split. Both splits:")
        rows = []
        for name, m in (("dev", dev), ("eval (held out)", ev)):
            if m:
                q = m["production"]
                rows.append({"split": name, "claims": q["claims"], "denied": q["denied"], "precision": q["precision"],
                             "recall": q["recall"], "ceiling": q["recall_ceiling"],
                             "FP rate": q["false_positive_rate"], "right code": q["code_accuracy"],
                             "right code (raw)": q["code_accuracy_raw"], "missed": q["fn"],
                             "false alarms": q["fp"]})
        help_ = {"ceiling": "The best recall possible: opaque D99 denials have no visible cause.",
                 "FP rate": "False-positive rate: paid claims wrongly flagged as denials.",
                 "right code": "Code accuracy, normalized labels (Summit 'amendment 3' D99s count as D10).",
                 "right code (raw)": "Code accuracy against exactly the code the payer sent.",
                 "missed": "Denied claims predicted paid.", "false alarms": "Paid claims predicted denied."}
        rate = {c: st.column_config.NumberColumn(c, format="percent", width="small", help=help_.get(c)) for c in
                ("precision", "recall", "ceiling", "FP rate", "right code")}
        rate["right code (raw)"] = st.column_config.NumberColumn("right code (raw)", format="percent", width=105,
                                                                 help=help_["right code (raw)"])
        count = {c: st.column_config.NumberColumn(c, width="small", help=help_.get(c))
                 for c in ("claims", "denied", "missed", "false alarms")}
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={**rate, **count})

        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown(f"**Denials caught, by the payer's reason ({which})**")
            order, bars, ends = [], [], []
            for c_, m in sorted(p["by_code"].items()):
                actual, exact = int(m.get("actual", 0)), int(m.get("exact", 0))
                if not actual:
                    continue
                name = f"{c_} · {CODE_NAME.get(c_, c_)}"
                order.append(name)
                bars += [{"reason": name, "outcome": "Caught, right code", "claims": exact, "k": 0},
                         {"reason": name, "outcome": "Missed or wrong code", "claims": actual - exact, "k": 1}]
                ends.append({"reason": name, "actual": actual, "label": f"{exact} of {actual}"})
            caught = pd.DataFrame(bars)
            longest = max(e["actual"] for e in ends)
            chart = alt.Chart(caught).mark_bar(size=16, stroke="#ffffff", strokeWidth=2).encode(
                y=alt.Y("reason:N", sort=order, title=None,
                        axis=alt.Axis(ticks=False, domain=False, labelLimit=220, labelPadding=8, labelColor=INK)),
                x=alt.X("sum(claims):Q", title="Denied claims", stack="zero",
                        scale=alt.Scale(domain=[0, longest * 1.3], nice=False),
                        axis=alt.Axis(gridColor="#e7e7e7", domain=False, ticks=False, tickCount=4, labelColor=INK_2,
                                      titleColor=INK_2)),
                color=alt.Color("outcome:N", title=None, legend=alt.Legend(orient="top", labelColor=INK),
                                scale=alt.Scale(domain=["Caught, right code", "Missed or wrong code"],
                                                range=[BLUE, ORANGE])),
                order=alt.Order("k:Q"),
                tooltip=[alt.Tooltip("reason:N", title="Reason"), alt.Tooltip("outcome:N", title="Outcome"),
                         alt.Tooltip("claims:Q", title="Claims")])
            tips = alt.Chart(pd.DataFrame(ends)).mark_text(align="left", dx=6, color=INK, fontSize=12).encode(
                y=alt.Y("reason:N", sort=order), x="actual:Q", text="label:N")
            st.altair_chart((chart + tips).properties(height=alt.Step(26)), width="stretch")
            only_opaque = p.get("fn") == p.get("opaque_d99_denials")
            if only_opaque:
                st.caption("Every miss is an opaque D99 (\"contact payer\", no visible cause): nothing in the claim "
                           "predicts it, which is why recall stops at its ceiling.")
            with st.expander("Show as a table"):
                st.dataframe(pd.DataFrame(ends).rename(columns={"actual": "denied", "label": "caught"}),
                             hide_index=True, width="stretch")
        with g2:
            st.markdown(f"**By payer ({which})**")
            payer_rows = [{"payer": f"{PAYER_NAME.get(k_, k_)} ({k_})", "precision": m.get("precision"),
                           "recall": m.get("recall"), "false-positive rate": m.get("false_positive_rate")}
                          for k_, m in p["by_payer"].items()]
            st.dataframe(pd.DataFrame(payer_rows), hide_index=True, width="stretch", column_config={
                "payer": st.column_config.TextColumn("payer", width=125),
                "precision": st.column_config.ProgressColumn("precision", format="percent", min_value=0, max_value=1,
                                                             width=120),
                "recall": st.column_config.ProgressColumn("recall", format="percent", min_value=0, max_value=1,
                                                          width=120),
                "false-positive rate": st.column_config.NumberColumn("FP rate", format="percent", width=70)})
            if only_opaque:
                st.caption("Recall differs by payer only through how many opaque D99s each payer issued.")
        st.warning("These are synthetic data whose outcomes follow rules like these, so treat the scores as an upper "
                   "bound for real payers, not a forecast. The Summit whole-hour rule is inferred, not published.")

    st.divider()
    st.subheader("The AI second reading, checked against past claims")
    llm = load_json("llm_metrics_dev.json") or load_json("llm_metrics_eval.json")
    if not llm:
        st.info("No AI evaluation yet. Run `python -m src.evaluator --llm --split dev --limit 40` (about $0.02, cached).")
    else:
        n = llm["counts"]
        st.caption(f"Haiku 5.5 on {llm['claims']} past flagged claims (stratified: bulletin-governed and multi-rule "
                   "claims first), scored against what the payer actually did. Small sample: read the counts, not just "
                   "the rates.")
        dis = llm["disagreements"]
        right = [d["right"] for d in dis]
        st.markdown(f"**The AI disagreed with the rules on {len(dis)} of {llm['claims']} claims. The payer agreed with "
                    f"the rules on {right.count('rules')} of them and with the AI on {right.count('model')}.** "
                    f"AI confidence averaged {llm['mean_confidence_when_model_right'] or '—'} when it was right and "
                    f"{llm['mean_confidence_when_model_wrong'] or '—'} when it was wrong. "
                    "This is why the rules decide and the AI only explains.")
        checks = [("Returned a valid structured result", "parsed_rate"),
                  ("Cited a real section of this payer's documents", "citation_valid_rate"),
                  ("Cited the bulletin where a bulletin governs", "bulletin_citation_rate"),
                  ("Agreed with the rules' denial code", "agrees_with_rules_rate"),
                  ("AI's own code matched the payer", "model_code_accuracy"),
                  ("Rules' code matched the payer (same claims)", "rules_code_accuracy_same_claims"),
                  ("Sent to a person by the guards", "review_rate")]
        l1, l2 = st.columns([3, 2], gap="large")
        l1.dataframe(pd.DataFrame([{"check": label_, "share": n[key]["rate"],
                                    "count": f"{n[key]['hits']} of {n[key]['n']}" if n[key]["n"] else "—"}
                                   for label_, key in checks]),
                     hide_index=True, width="stretch", column_config={
                         "check": st.column_config.TextColumn("Check", width=300),
                         "share": st.column_config.ProgressColumn("Share", format="percent", min_value=0, max_value=1),
                         "count": st.column_config.TextColumn("Count", width="small")})
        with l2:
            if dis:
                st.markdown("**Where they disagreed**")
                st.dataframe(pd.DataFrame([{"claim": d["claim_id"], "rules fired": d["hits"], "rules": d["rules"],
                                            "AI": d["model"], "payer": d["actual"], "right": d["right"]}
                                           for d in dis]), hide_index=True, width="stretch",
                             column_config={c: st.column_config.TextColumn(c, width=w) for c, w in
                                            (("claim", 72), ("rules fired", 78), ("rules", 48), ("AI", 40),
                                             ("payer", 50), ("right", 56))})
            st.caption(f"Cost of this evaluation run: ${llm['cost_usd_this_run']:.4f} "
                       f"({llm['live_calls']} API calls, {llm['cache_hits']} served from the cache).")
    st.caption(f"Page loaded {datetime.now():%H:%M:%S}.")
