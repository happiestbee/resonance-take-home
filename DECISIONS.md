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

## Slice 2 — rules engine and backtest (verified)
- Verify: `pytest -q tests/test_rules.py` (91 passed; whole suite 129) and `python -m src.evaluator --rules-only --split dev --check-targets` (exit 0).
- **Precedence is payer-specific, not global.** Learned from DEV co-occurrences only; zero pairwise contradictions inside any payer. A single global order is impossible (D03>D05>D06>D02>D03 would cycle across payers). Key findings: Northwind and Harbor check units-vs-EVV (D09) before authorization (D07/D08); Summit checks authorization and its whole-hour rule (D10) before D09. Pairs never seen together on dev (e.g. D04 vs D07) keep a default placement, so those are untested guesses.
- **Stateful replay covers history + to_check together in submission order** (ties by claim_id). The naive history-only drawdown found in the inspection missed 12 D02 denials because unsubmitted claims also draw units; including them with their predicted outcome fixed that (D02 dev recall 45/45). Cost: one dev false positive (C012372, a paid claim flagged D02) whose authorization is shared with an earlier-submitted to-check claim that we predict paid. State that depends on a predicted outcome is an inherent residual.
- Two state modes are reported. *Production*: a history claim's real outcome feeds the state (earlier claims are already adjudicated). *Free-running*: predictions feed the state (harsher).
- **Dev (2,679 claims, 767 denied), production mode:** precision 0.9986, recall 0.9439, FPR 0.0005, code accuracy 1.0 normalized / 0.989 raw, denied-$ recall 0.9455. TP 724, FP 1, FN 43 (all 43 are opaque D99).
- **Eval (1,151 claims, 332 denied), scored once, rules frozen:** production precision 1.0, recall 0.9458, FPR 0.0, code accuracy 1.0 normalized / 0.9873 raw, denied-$ recall 0.9499. TP 314, FP 0, FN 18 (all opaque D99). Free-running: precision 0.9937 (2 FP), FPR 0.0024, code accuracy 0.9968 normalized. All four targets met on both splits.
- Recall equals the ceiling on both splits: every denial that is not an opaque D99 was caught. By payer, recall is 0.93–0.95 and precision 0.99–1.0.
- **Read these numbers with care.** The data pack is synthetic and its labels appear to be generated by exactly these kinds of rules, so near-perfect scores are an upper bound for real payers, not a forecast. The honest limits are the 61 unpredictable D99s (5.5% of denials), the untested guesses in precedence, the Summit rule that is inferred rather than documented, and the dependence of D02/D06/D05 on state.
- `python -m src.evaluator --rules-only --split eval` now refuses to run again once `outputs/metrics_eval.json` exists (needs `--allow-eval-rerun`), so eval stays a one-time measurement.
- One test expectation of mine was wrong and was corrected (2026-09-02 is a Wednesday, weekday 2). No rule code or other assertion was changed to make a test pass.
