# DECISIONS

## 2026-12-03 — Data inspection baseline
- 3,830 unique historical claims (32 duplicate export rows removed); 28.7% denied; $114.9k of $377.5k billed (30.4%).
- Top drivers: D09 (239), D03 (218), D01 (181) = 58% of denials / 55% of denied $. D06 is #4 by $ ($15.0k, Harbor only).
- Single-rule replays matched 100% of D01/D03/D04/D05/D06/D09 with 0 paid claims flagged; D02 naive drawdown 53/65.

## 2026-12-03 — v1 scope and rules-vs-AI boundary
- Deterministic rules are authoritative for predicted status + denial code (auditable, $0, testable).
- Haiku 5.5 is advisory only, on rule-flagged claims: fix guidance + policy citation; disagreement or confidence < 0.75 → human review. It never changes the verdict.
- Summit "Contract amendment 3" (whole-hour units, DOS ≥ 2026-07-01) is undocumented; encoded as an inferred D10 rule; always human review.
- Out of scope: opaque D99 prediction, LLM on clean claims, auto-generating rules from docs, auto-submit, EDI, unbilled-visit detection.

## 2026-12-03 — Evaluation protocol
- 70/30 split stratified by payer × outcome, seed 42, frozen in splits/ before rule code; eval scored once after rules freeze.
- Metrics reported on raw labels AND normalized labels (amendment-D99 → D10; opaque D99 excluded from code accuracy, kept in recall).
- Disclosure: the read-only inspection viewed the full history. Rules are sourced from payer docs; only precedence and the Summit rule are data-derived, and both are tuned on dev only.
- Interpretations: "within N days" = lag ≤ N; "from 1 Sept" = on or after; overnight visit → clock-in date; 8-minute rule Northwind only; manual_edit_pending EVV = unverified.

## 2026-12-03 — Build environment
- Branch `v1-build`; `.venv` with pandas 3.1.2, pydantic 2.14.4, anthropic 2.16.0, pytest 9.2.0, streamlit 1.68.0 (the inspection numbers above were produced on pandas 2.3.3, so slice 1 re-verifies them).
- `data/`, the exercise PDF and the DOCX are left untracked and are not committed by the slice commits.

## Slice 1 — loader and frozen split (verified)
- Verify: `pytest -q tests/test_loader.py` (38 passed) and `python -m src.evaluator --split-report` (exit 0).
- Inspection numbers reproduce on pandas 3.1.2: 3,862 raw rows → 3,830 unique claims (32 duplicates removed), 1,099 denied (28.7%), $377,464 billed, $114,913 denied; 546 to check; 5,076 EVV visits (5,067 patient/service/days); 780 authorizations.
- Payer docs split into 19 citable sections (e.g. `PY01 manual §6.1`, `PY03 manual §9.3`, `PY02 bulletin 2026-08`); this is the citation whitelist for slice 3.
- Split frozen in `splits/dev_eval_split.csv` (seed 42): dev 2,679 claims (767 denied), eval 1,151 claims (332 denied), 29 payer×outcome strata, worst deviation from 30% eval 0.50 claims. Slightly different from the plan's ~2,681/~1,149 because rounding is per stratum.
- Loader fails loudly (unmapped payer, unparseable date, same claim_id with different content, status/denial_code disagreement) instead of coercing.
