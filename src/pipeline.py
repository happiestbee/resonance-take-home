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

from src.llm_triage import (MODEL, BudgetError, MissingApiKey, TriageOutcome, Triager,
                            check_budget, select_for_triage)
from src.loader import load_all
from src.rules import Context, RuleVerdict, replay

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


def write_outputs(items: list[tuple[dict, RuleVerdict]], outcomes: dict[str, TriageOutcome], out_dir: Path) -> None:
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
                     "review_reasons": ",".join(o.review_reasons) if o else ""})
        rich.append({"claim": c, "verdict": verdict.model_dump(), "needs_review": needs_review,
                     "triage": o.model_dump() if o else None})
    pd.DataFrame(flat).to_csv(out_dir / "results.csv", index=False)
    (out_dir / "review_queue.json").write_text(json.dumps(rich, indent=2, default=str))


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

    if not args.rules_only:
        chosen = select_for_triage(items, None if args.all else args.limit)
        triager = Triager(pack.docs, pack.reference, Context.from_pack(pack))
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

    write_outputs(items, outcomes, OUTPUT_DIR)
    print(f"wrote   {OUTPUT_DIR / 'results.csv'} and {OUTPUT_DIR / 'review_queue.json'}")
    if args.out:
        write_predictions(items, args.out)
        print(f"wrote   {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
