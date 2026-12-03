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
