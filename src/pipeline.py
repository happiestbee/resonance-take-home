"""Pipeline: load -> deterministic rules (all claims, $0) -> gate -> Haiku triage (flagged claims) -> outputs.

    python -m src.pipeline --limit 15                         # rules on all 546, LLM triage on up to 15 flagged
    python -m src.pipeline --rules-only --all --out predictions.csv   # rules only, writes the predictions file

The rules verdict is the prediction. The LLM never changes it. Nothing is submitted or edited: the outputs
(`outputs/results.csv`, `outputs/review_queue.json`) feed the human review queue in `app.py`.
Live API calls are capped by --limit (default 20), estimated before they run, and need --approve-cost above
50 calls. Run with the shell's ANTHROPIC_API_KEY; cached results work offline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.llm_triage import (MODEL, BudgetError, MissingApiKey, TriageOutcome, Triager, build_payload,
                            check_budget, select_for_triage)
from src.loader import load_all
from src.rules import PAYER_RULES, Context, RuleVerdict, replay, supported_units

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
DEFAULT_LIMIT = 20


def claim_items(pack, verdicts: list[RuleVerdict]) -> list[tuple[dict, RuleVerdict]]:
    """The unsubmitted claims paired with their rules verdicts."""
    by_id = {v.claim_id: v for v in verdicts if v.source == "to_check"}
    return [(c, by_id[c["claim_id"]]) for c in pack.to_check.to_dict("records")]


def write_predictions(items: list[tuple[dict, RuleVerdict]], path: Path) -> None:
    """The file the exercise asks for: claim_id,status,denial_code (code blank when paid)."""
    pd.DataFrame({"claim_id": [c["claim_id"] for c, _ in items],
                  "status": [v.predicted_status for _, v in items],
                  "denial_code": [v.predicted_code for _, v in items]}).to_csv(path, index=False)


def _jsonable_claim(claim: dict) -> dict:
    return {k: (f"{v:%Y-%m-%d}" if isinstance(v, pd.Timestamp) else v) for k, v in claim.items()}


ROUNDING_NOTE = {"8_minute": "8-minute rule", "floor": "whole 15-minute units"}


def claim_facts(claim: dict, verdict: RuleVerdict, ctx: Context) -> dict:
    """The EVV and authorization on file for a claim (the same facts the AI is shown), plus the units the
    verified time supports under the payer's rounding. The review queue shows them beside the rules' findings."""
    payload = build_payload(claim, verdict, ctx)
    evv = payload["evv"]
    if evv is not None:
        rounding = PAYER_RULES[claim["payer_id"]].rounding
        evv = {**evv, "units_supported": supported_units(evv["verified_minutes"], rounding),
               "rounding": ROUNDING_NOTE[rounding]}
    return {"evv": evv, "authorization": payload["authorization"]}


def write_outputs(items: list[tuple[dict, RuleVerdict]], outcomes: dict[str, TriageOutcome], out_dir: Path,
                  ctx: Context | None = None) -> None:
    out_dir.mkdir(exist_ok=True)
    flat, rich = [], []
    for claim, verdict in items:
        o = outcomes.get(claim["claim_id"])
        needs_review = bool(verdict.hits or verdict.review_flags or (o and o.triage.requires_human_review))
        c = _jsonable_claim(claim)
        flat.append({**c, "predicted_status": verdict.predicted_status, "predicted_code": verdict.predicted_code,
                     "hit_codes": ",".join(h.code for h in verdict.hits),
                     "review_flags": ",".join(verdict.review_flags), "needs_review": needs_review,
                     "triage_source": o.source if o else "", "risk_level": o.triage.risk_level if o else "",
                     "triage_confidence": o.triage.confidence if o else "",
                     "cited_policy_source": o.triage.cited_policy_source if o else "",
                     "suggested_fix": o.triage.suggested_fix if o else "",
                     "review_reasons": ",".join(o.review_reasons) if o else "",
                     "triage_error": o.error if o else ""})
        rich.append({"claim": c, "verdict": verdict.model_dump(), "needs_review": needs_review,
                     "triage": o.model_dump() if o else None,
                     "facts": claim_facts(claim, verdict, ctx) if ctx is not None else None})
    pd.DataFrame(flat).to_csv(out_dir / "results.csv", index=False)
    (out_dir / "review_queue.json").write_text(json.dumps(rich, indent=2, default=str))


# --- the human-in-the-loop layer: priority and the review log -----------------------------------------------

DECISIONS = ("approve", "override", "hold")
REVIEW_LOG_COLUMNS = ["timestamp", "claim_id", "decision", "reason", "reviewer", "predicted_code", "triage_source"]
RISK_WEIGHT = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}


def record_risk(rec: dict) -> str:
    """The AI's risk level when the claim was triaged, otherwise what the rules imply."""
    if rec["triage"]:
        return rec["triage"]["triage"]["risk_level"]
    v = rec["verdict"]
    return "HIGH" if v["predicted_status"] == "denied" else ("MEDIUM" if v["review_flags"] else "LOW")


def priority_score(rec: dict) -> float:
    """Queue order: risk weight x dollars, so a high-value likely denial comes first."""
    return RISK_WEIGHT[record_risk(rec)] * float(rec["claim"]["billed_amount"])


def attach_cached(items: list[tuple[dict, RuleVerdict]], outcomes: dict[str, TriageOutcome], triager: Triager) -> int:
    """Add every AI triage already saved in .cache/ to the queue. A cache read makes no API call and costs $0,
    so a rules-only rebuild never wipes explanations that were paid for earlier."""
    added = 0
    for claim, verdict in items:
        if claim["claim_id"] not in outcomes and verdict.needs_llm and triager.is_cached(claim, verdict):
            outcomes[claim["claim_id"]] = triager.triage(claim, verdict)
            added += 1
    return added


def build_rules_outputs(out_dir: Path | None = None) -> None:
    """Rules run ($0, no new LLM calls): enough to populate the review queue, plus any cached AI triage."""
    pack = load_all()
    items = claim_items(pack, replay(pack))
    ctx = Context.from_pack(pack)
    outcomes: dict[str, TriageOutcome] = {}
    attach_cached(items, outcomes, Triager(pack.docs, pack.reference, ctx))
    write_outputs(items, outcomes, out_dir or OUTPUT_DIR, ctx)


def append_decision(out_dir: Path, claim_id: str, decision: str, reason: str = "", reviewer: str = "",
                    predicted_code: str = "", triage_source: str = "") -> dict:
    """Record a specialist's decision. Nothing is submitted or edited; this is only a log."""
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    if decision == "override" and not reason.strip():
        raise ValueError("an override needs a reason")
    row = {"timestamp": pd.Timestamp.now().isoformat(timespec="seconds"), "claim_id": claim_id,
           "decision": decision, "reason": reason.strip(), "reviewer": reviewer.strip(),
           "predicted_code": predicted_code, "triage_source": triage_source}
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "review_log.csv"
    pd.DataFrame([row], columns=REVIEW_LOG_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)
    return row


def latest_decisions(out_dir: Path) -> dict[str, dict]:
    """The most recent decision per claim (the log is append-only, so history is kept)."""
    path = out_dir / "review_log.csv"
    if not path.exists():
        return {}
    log = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {r["claim_id"]: r for r in log.to_dict("records")}


def summarize_rules(items: list[tuple[dict, RuleVerdict]]) -> None:
    n = len(items)
    denied = [(c, v) for c, v in items if v.predicted_status == "denied"]
    codes = pd.Series([v.predicted_code for _, v in denied]).value_counts().sort_index()
    flagged = sum(1 for _, v in items if v.needs_llm)
    dollars = sum(c["billed_amount"] for c, _ in denied)
    print(f"rules   {n} claims: {len(denied)} predicted denied (${dollars:,.0f} at risk), {n - len(denied)} predicted paid; "
          f"{flagged} flagged for AI triage")
    print("        by code: " + ", ".join(f"{k} {v}" for k, v in codes.items()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.pipeline", description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help=f"max flagged claims to triage with the LLM (default {DEFAULT_LIMIT})")
    ap.add_argument("--all", action="store_true", help="no limit: triage every flagged claim (needs --approve-cost above 50 calls)")
    ap.add_argument("--rules-only", action="store_true", help="rules only: no LLM, $0")
    ap.add_argument("--dry-run", action="store_true", help="print the LLM cost estimate and stop")
    ap.add_argument("--approve-cost", action="store_true", help="confirm you have seen the estimate for more than 50 live calls")
    ap.add_argument("--out", type=Path, help="also write predictions (claim_id,status,denial_code) to this path")
    args = ap.parse_args(argv)

    pack = load_all()
    verdicts = replay(pack)
    items = claim_items(pack, verdicts)
    summarize_rules(items)
    outcomes: dict[str, TriageOutcome] = {}
    ctx = Context.from_pack(pack)
    triager = Triager(pack.docs, pack.reference, ctx)

    if not args.rules_only:
        chosen = select_for_triage(items, None if args.all else args.limit)
        est = triager.estimate(chosen)
        print(f"triage  {MODEL}: {est['selected']} flagged claims selected, {est['cached']} cached, {est['calls']} live calls")
        if est["calls"]:
            print(f"        estimate for the live calls: ~{est['prefix_tokens']:,} prefix tokens (cached after the first call) + "
                  f"~{est['dynamic_input_tokens']:,} claim tokens in, ~{est['output_tokens']:,} tokens out = ~${est['usd']:.4f}")
        else:
            print("        no live calls needed: every selected claim is already cached ($0.00, works offline)")
        if args.dry_run:
            return 0
        try:
            check_budget(est["calls"], args.approve_cost)
            for claim, verdict in chosen:
                outcomes[claim["claim_id"]] = triager.triage(claim, verdict)
        except BudgetError as e:
            print(f"STOPPED: {e}")
            return 2
        except MissingApiKey as e:
            print(f"STOPPED: {e}")
            return 2
        got = list(outcomes.values())
        print(f"        done: {len(got)} claims | {sum(o.source == 'llm' for o in got)} API calls, "
              f"{sum(o.source == 'cache' for o in got)} cache hits, {sum(o.source == 'fallback' for o in got)} fallbacks")
        print(f"        tokens: {sum(o.input_tokens for o in got):,} in, {sum(o.output_tokens for o in got):,} out, "
              f"{sum(o.cache_read_tokens for o in got):,} cache-read, {sum(o.cache_write_tokens for o in got):,} cache-write "
              f"| cost ${sum(o.cost_usd for o in got):.4f}")
        print(f"        human review required on {sum(o.triage.requires_human_review for o in got)} of {len(got)} triaged claims")
        for o in got:
            if o.source == "fallback":
                print(f"        fallback {o.claim_id}: {o.error} (the rules' explanation is shown instead; retried next run)")

    attached = attach_cached(items, outcomes, triager)
    if attached:
        print(f"cache   {attached} more AI triage result(s) from earlier runs added to the queue (no API calls)")
    write_outputs(items, outcomes, OUTPUT_DIR, ctx)
    print(f"wrote   {OUTPUT_DIR / 'results.csv'} and {OUTPUT_DIR / 'review_queue.json'}")
    if args.out:
        write_predictions(items, args.out)
        print(f"wrote   {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
