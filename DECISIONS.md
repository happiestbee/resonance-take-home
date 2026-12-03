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

## Slice 3 — Haiku 5.5 triage and pipeline (verified)
- Verify: `pytest -q tests/test_llm_triage.py` (60 passed; whole suite 190) and `python -m src.pipeline --limit 15`. The first run made 15 live calls; the rerun made 0 calls: **15/15 cache hits, $0.0000**, offline-capable.
- Rules on the 546 unsubmitted claims: 169 predicted denied ($17,787 at risk), 377 predicted paid; 181 (33%) flagged for AI triage (a rule hit, or a corrected claim / inferred rule / pending-EVV flag). Predicted denials by code: D01 28, D02 13, D03 26, D04 2, D05 27, D06 18, D07 9, D08 5, D09 24, D10 17.
- **Schema addition:** `TriageResult` has the six required fields plus `predicted_denial_code` (D01–D10, D99, NONE) so the model's reading can be compared with the rules engine mechanically instead of by parsing prose. `extra="forbid"`, confidence bounded to 0–1.
- **Guards (deterministic, re-applied to cached results):** `requires_human_review` is forced True on call/parse failure, confidence < 0.75, a citation that is not a real section of that payer's documents, a model code that disagrees with the rules, any rules flag (inferred rule, corrected claim, pending EVV), or the model's own request. Risk never ranks below what the rules say. The rules verdict is never modified. Fallback on failure restates the rules' own evidence with confidence 0.0.
- **API usage:** `claude-haiku-5-5` via `messages.parse(output_format=TriageResult, output_config={"effort": "low"})`, the static prefix (instructions, billing basics, denial codes, all payer documents, citable-source list) cached with `cache_control`; no sampling parameters (Haiku 5.5 rejects non-default values). 0 fallbacks in 15 calls.
- **Measured on the 15-claim live run:** 7,591 uncached input, 9,845 output, 56,532 cache-read, 4,038 cache-write tokens; $0.0068 total. That is ~$0.00042 per call at steady state (506 claim tokens + 656 output tokens + a 4,038-token cached prefix). My pre-run estimate ($0.0037) was low (3.5 chars/token and 350 output tokens guessed); the estimator is now calibrated to these figures and predicts $0.0066 for 15 fresh calls.
- **Cost projections (replacing the plan's):** about $0.14 per 1,000 claims at the observed 33% flagged rate (≈331 calls); about $0.08 to triage all 181 flagged unsubmitted claims; about $0.42 per 1,000 if every claim were triaged. Output tokens are ~70% of the spend.
- **Quality read of the 15 outputs (by hand):** all citations valid; no code disagreements; the Northwind 45-day bulletin was cited instead of the base manual; the weekend-modifier rule was correctly judged not to apply to a weekday; arithmetic checked out; honest 0.6 confidence on the inferred Summit rule and on a D02 whose authorization history was not visible. Haiku set `requires_human_review` on 8 of 15, inconsistently (it flagged D05/D01/D06/D08 and not D03/D07/D09/D02/D04), so that field is not a reliable signal on its own; the queue treats every rule hit as reviewable regardless.
- **Spend guardrails in code:** `--limit` (default 20), the estimate is printed before any call, more than 50 live calls need `--approve-cost`, a missing `ANTHROPIC_API_KEY` stops the run instead of faking results, `--dry-run` prints the estimate only. No run over all claims has been made. A full 181-claim triage (~$0.08) needs your explicit approval.
- Fixed during the slice: the prompt's citable-source list followed document load order, so the cacheable prefix was not order-independent (caught by a determinism test; now sorted). Two of my own test expectations were wrong and were corrected; no behavior was weakened.

## Slice 4 — human-in-the-loop UI and deliverables (verified)
- Verify: `pytest -q tests/test_app.py` (20 passed incl. the predictions-file validity check) and `python -m src.pipeline --rules-only --all --out predictions.csv` (exit 0). Whole suite: 210 passed.
- `predictions.csv` (committed deliverable): 546 unique claim ids, 377 paid, 169 denied (D01 28, D02 13, D03 26, D04 2, D05 27, D06 18, D07 9, D08 5, D09 24, D10 17), code present exactly when denied; produced by the rules only, $0.
- `app.py`: KPI row, filterable queue ordered by risk weight × billed $ (high-value likely denials first), claim detail with every rule hit, its evidence and the quoted policy text, the AI second reading when present, and Approve / Override (reason required) / Hold written to `outputs/review_log.csv` (append-only; the latest decision per claim is shown). A second tab shows the backtest. The app never calls the API and never edits or submits a claim (a test asserts the queue file is unchanged after a decision).
- **UX trap found and fixed:** a `--rules-only` rebuild rewrote `review_queue.json` without triage, wiping explanations already paid for. Every queue build now attaches any triage already in `.cache/` (a file read: no client, no API call, $0). A test asserts that a cache read never creates a client.
- Verification actually performed: AppTest drives the real `app.py` headlessly (render, filters, approve, override with and without a reason, hold, both backtest states, and the real 546-claim queue), and `streamlit run app.py --server.headless true` returned health `ok` with HTTP 200. **Not done:** I have not looked at the page in a browser, so layout and visual polish are unchecked. Do that before the demo.
- Streamlit 1.68 deprecates `use_container_width`; the app uses `width="stretch"`.
- CLAUDE.md "Commands" section updated now that the scaffolding exists.
- `data/`, the exercise PDF and the DOCX remain untracked, so a fresh clone needs the data pack placed in `data/`; the tests that need it skip when it is absent.

## Full triage run — all 181 flagged unsubmitted claims (approved by the user)
- Approval and guardrails: the printed estimate was ~$0.068 for 166 live calls (15 already cached) against the ~$0.08 approved; run with `--all --approve-cost`. Total spend on the API for this project: $0.0068 (15-claim check) + $0.0820 = **$0.0888**.
- Result: 181/181 triaged, 166 live calls, 0 fallbacks, 0 invalid citations. Tokens for the 166 calls: 87,318 uncached in, 132,234 out, 666,270 cache-read, 4,038 cache-write. Output averaged 797 tokens per call (656 on the first 15), $0.00049 per call.
- The estimate was ~20% low ($0.068 vs $0.082) because 15 calls was too small a sample for output length. `EST_OUTPUT_TOKENS` raised to 800. Measured projections: ~$0.16 per 1,000 claims at the 33% flagged rate; ~$0.49 per 1,000 if every claim were triaged.
- Confidence: mean 0.86, minimum 0.50, 36 claims below 0.75. 133 of 181 require human review, every one of them including a `model_requested_review`; the model asks for review on most claims (D01 28/28, D05 25/27, D10 17/17, D03 20/26, but D09 only 6/24, D04 0/2), so it is a weak signal and the code-side guards remain the control.
- **All 11 disagreements with the rules are Summit's inferred D10.** In 10 the claim also tripped a documented rule (D09 ×6, D03 ×3, D02 ×1) and Haiku chose that over D10; in 1 it said NONE for a single-hit D10. The 6 single-hit D10 claims all agree. The model cannot know that, in the history, Summit reports D10 ahead of D09 (the payer-specific order was learned from data and is not in the prompt), and it is sceptical of an unpublished rule, which is a defensible reading. No prediction changed: the rules are authoritative and the inferred-rule flag already sent all 18 D10-flagged claims to a person.
- Possible v2 follow-up, not done: put each payer's learned precedence order in the (cached) prompt so the model's second reading is comparable, and measure whether the disagreements fall.
- Predictions unchanged: `predictions.csv` is produced by the rules only and was identical after this run.

## Review against the brief — analysis, an AI evaluation on dev, and fixes
**Free analysis (rules only, no API).**
- Corrected claims: each of the 14 fixes the problem its original was denied for. Twelve are now predicted paid. C021766 is predicted D10, with both D10 and D09 firing, and C021797 is predicted D02.
- The 27 predicted D05 duplicates each bill the same units as an earlier claim for the same patient, service and date, submitted 2 to 42 days earlier (median 17). The earlier claim was a paid history claim 18 times, another unsubmitted claim 7 times and a D99 history claim twice.
- No unsubmitted claim is submitted before or on its date of service.

**Untested precedence is now visible.**
- In 29 predicted denials more than one rule fires. `rules.OBSERVED_PAIRS` records the code pairs seen on dev where the payer reported one of the codes that fired. `evaluator.precedence_evidence` recomputes them, and a test checks they still match the data and never contradict `PRECEDENCE`.
- A payer checks rules in one fixed order, so a chain of observations also counts as evidence (Summit D10>D09 and D09>D03 imply D10>D03).
- The new review flag `untested_precedence` fires when no past claim supports the reported code over another code that fired. It hits 3 unsubmitted claims and 3 history claims:
  - C019690 (Harbor, D08 over D06)
  - C021703 (Harbor, D09 over D05)
  - C021680 (Summit, D03 over D05)
- Counting only direct pairs would have flagged 7 claims. The 4 Summit D10 cases are covered by chains.
- The status is "denied" either way; only the reported code is uncertain. `predictions.csv` is byte-identical and the backtest is unchanged.
- The flag is part of the triage payload, so those 3 claims were re-triaged: 3 calls, $0.0019. All 3 came back with low confidence (0.6–0.7).

**AI evaluation on dev (`python -m src.evaluator --llm --split dev --limit 40`).** The plan budgeted ~$0.02 for this.
- The sample is 40 flagged past claims, stratified by actual outcome × kind, hard cases first: 4 bulletin-governed, 17 multi-hit, 19 single-rule.
- The model sees only the fields an unsubmitted claim has. A test checks that status, denial code and remark never reach the prompt.
- Results:

  | Check | Result |
  |---|---|
  | Parsed | 40/40 |
  | Valid citation | 40/40 |
  | Cited the bulletin where a bulletin governs | 4/4 |
  | Agreed with the rules | 37/40 |
  | Model's code matched the payer | 36/40 |
  | Rules' code matched the payer (same claims) | 39/40 |
  | Sent to a person | 28/40 |

- All four targets were met.
- **In all 3 disagreements the payer sided with the rules:**
  - two Summit D10+D09 claims where the payer reported D10;
  - one Northwind D02+D03 claim where the payer reported D02.
- Mean confidence was 0.86 when the model was right and 0.68 when it was wrong. The disagreement guard sent every disagreement to a person.
- The only claim the rules got wrong is the dev false positive C012372 (predicted D02, actually paid). The model agreed with the rules at confidence 0.92, so the second reading does not catch stateful errors. The claim still reaches a person, because every predicted denial is in the queue.
- **What this means for the 11 disagreements in the unsubmitted queue.** Six are Summit D10+D09, an order observed directly on dev. They are very likely model errors, and the guard already routes them to a person.
- The prompt stays at v1, because changing it would invalidate the cache for all 181 queue results. Putting the learned order into the prompt remains the v2 idea, and it now has a harness to measure it.

**Root cause of a failure, and the fix.**
- The first evaluation run had 1 fallback (C007725). It failed validation on every retry.
- Diagnosis took one raw call costing $0.0008. The 891-character answer had used **1,484 output tokens**. Claude Haiku 5.5 always runs adaptive thinking, and thinking counts toward `max_tokens`, so the 1,500 cap truncated the JSON on harder claims.
- Fixes:
  - `MAX_TOKENS` raised from 1,500 to 4,000. Only generated tokens are billed, and the cache key is unaffected.
  - The call is now `messages.create` with `output_config.format` built by the SDK's public `anthropic.transform_schema`, with pydantic validation done locally. This sends exactly the request `messages.parse` sends, but a failure keeps the billed usage and names its cause: `truncated`, `schema_violation: <field> (<type>)`, `no_output`, or `api_error: HTTP <code>`.
  - The reason appears in results.csv, the evaluation output and the app.
- Before this fix a failed parse was recorded as $0 even though it had been billed. Two such calls (~$0.0016) went unrecorded.
- After the fix: 40/40 parsed, and the 39 cached results still hit.

**Human-in-the-loop bug fixed.** The override-reason box had one widget key for every claim. A reason typed for one claim stayed in the box when the reviewer opened the next, so an override could be logged on the wrong claim with a stale reason. The box is now keyed per claim. The new test finds the box by position. I confirmed it fails against the old shared key and passes with the fix.

**Smaller changes.**
- Flag messages moved to `rules.FLAG_MESSAGES`; the app tolerates unknown flags.
- The claim picker's labels are computed once per render, no longer by re-indexing the table for every option.
- The Eval tab shows the AI evaluation and who was right when the two disagreed.

**Tests:** 253 passing, up from 210:
- loader 39
- rules 106
- triage 69
- evaluator 16 (new: end-to-end split report, dev backtest, the eval re-run guard, and the AI evaluation with a fake client, covering leakage, the cache, dry run, budget and missing key)
- app 23

**API spend.** Total for the project ≈ **$0.115** of the $40 credit:

| Item | Cost |
|---|---|
| 15-claim check | $0.0068 |
| Full queue triage | $0.0820 |
| Dev AI evaluation | $0.0216 |
| Unrecorded failed parses | ~$0.0016 |
| Diagnosis call | $0.0008 |
| Re-triage of the 3 newly flagged claims | $0.0019 |

## Review queue redesign: more readable, more informative
I checked the layout itself for the first time, using screenshots from headless Chromium driven by Playwright from a script outside the repo; nothing was added to requirements. Each problem found, and what changed:
- **The default red accent clashed with "denied" red.** A blue accent now comes from `.streamlit/config.toml`, so red only ever means a predicted denial. The Deploy toolbar is hidden.
- **Raw column names and jargon in the queue table** (`claim_id`, "cache", an all-ticked "needs review" box). The table now shows:
  - the claim;
  - payer · service;
  - the service date, units and billed amount;
  - the prediction with the code's meaning (e.g. "D06 · Daily unit cap");
  - the risk;
  - an **Also check** column listing only the reasons beyond the denial itself (inferred rule, AI disagrees, low AI confidence, corrected claim, EVV pending, code order untested, AI call failed);
  - the decision.
- **No view of the batch as a whole.** A batch overview has two ranked single-hue bar charts, each with its value at the bar's tip:
  - $ at risk by predicted denial reason;
  - why claims are in front of a person.
  
  The AI's own "please review" is not counted, because it asks on most claims.
- **The evidence a specialist would check wasn't on screen.** Each claim now shows "Evidence on file": EVV visits and status, verified minutes, the units that time supports under the payer's rounding, and the authorization's patient, service, window and units. `pipeline.claim_facts` computes these at build time from the same payload the AI sees, so the app still never reads raw data.
- **The claim detail was hard to scan.** It now has:
  - a verdict banner;
  - each rule hit as a card marked "Reported code", "Also fails" or "Inferred rule";
  - the AI's suggested fix first, with a confidence bar;
  - a badge when the AI reads the code differently from the rules (for example "Reads it as D03, not D10").
- **The Eval tab was walls of 1.0s.** It now has:
  - held-out headline tiles, each with its target;
  - a stacked bar of denials caught versus missed by the payer's reason. Every miss is an opaque D99; that caption is shown only while it is true.
  - progress-bar columns for per-payer results and the AI checks;
  - a table of where the AI and the rules disagreed.
- **Chart colors are validated, not eyeballed.** The two-series chart uses categorical slots 1 and 2 (blue and orange), checked with the palette validator: colorblind ΔE 26.6, normal-vision ΔE 35.2. The orange is below 3:1 contrast against white, so the chart prints the counts and offers a table view.
- **Screenshots caught three things the tests could not:**
  - a bar label clipped at the chart edge;
  - a stacked chart whose fixed height compressed the rows and dropped every other label (now sized per row);
  - table columns pushed off-screen.
- **Tests:** 258 passing. One app-test assertion was updated to the reworded disagreement sentence; its meaning is unchanged (rules 1, AI 0). New tests cover:
  - the build-time facts;
  - the evidence panel;
  - the Also check column;
  - the overview charts;
  - the disagreement badge.

## 2026-12-03 — Packaging for submission
- **Public GitHub repo** (the user's choice): github.com/happiestbee/resonance-take-home. It holds the synthetic data pack, every saved AI response (`.cache/`, 224 files) and the evaluation record (`outputs/metrics_*.json`, `results_eval.csv`, `llm_*_dev.*`). A reviewer can run everything offline with no API key and at $0.
- **Why the evaluation record is committed:**
  - The held-out eval is scored once.
  - `metrics_eval.json` is both the record of that run and the guard against repeating it. Without it, a fresh clone would lose the guard.
  - All other outputs are rebuilt for $0 from `data/` and `.cache/`.
  - `review_log.csv` stays local.
- **Kept out:**
  - the exercise brief (PDF and DOCX, now gitignored);
  - API keys. A scan of committed files and session transcripts for key-shaped strings found none.
- **Verified on a fresh clone with a new venv and no `ANTHROPIC_API_KEY`:**
  - `pytest -q`: 258 passed;
  - the split report, the dev backtest and the AI eval all meet their targets, with the AI eval running 0 API calls;
  - the eval guard still refuses a second run;
  - `predictions.csv` regenerated byte-identical;
  - re-running left the committed files unchanged;
  - starting the app with no `outputs/` rebuilt the queue with all 181 AI notes from the cache, checked by screenshot.
- **Design sketch:** `docs/design.png`, rendered from `docs/design.html`. The demo script is `docs/DEMO.md`; every example claim in it was checked against the data.
