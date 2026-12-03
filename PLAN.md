# PLAN — Pre-Submission Denial Predictor (v1 demo)

## Goal
Before each unsubmitted claim goes out, predict **paid vs denied, and which denial code**. Then show a billing specialist the evidence, the policy citation and a concrete fix to approve or override. Success is measured on a held-out slice of the claims history.

**Deliverables:** `predictions.csv` (`claim_id,status,denial_code`) for all 546 claims to check · a Streamlit review queue · a metrics report.

**Decisions confirmed (2026-12-03):**
- Haiku 5.5 is **advisory only**. Rules decide status and code; Haiku writes the fix and citation.
- Summit "amendment 3" is encoded as an inferred D10 rule, and every hit goes to human review.
- The eval reports both raw and normalized labels.

## Scope
**In scope (v1)**

| Layer | What it does |
|---|---|
| Deterministic rules (100% of claims) | D01 EVV missing or unverified · D09 units > EVV time (Northwind 8-minute rule, otherwise floor) · D03 timely filing (Northwind 30 days, or 45 days for DOS ≥ 2026-08-01; Summit 60 days; Harbor none) · D07 missing auth · D08 auth patient/service/date mismatch · D04 Harbor T1019 modifier (U2; U3 on weekends for DOS ≥ 2026-09-01) · D10 Summit whole-hour rule (DOS ≥ 2026-07-01) · **stateful, replayed in submission order:** D02 auth drawdown, D05 duplicates, D06 Harbor 32-unit daily cap · precedence picks the single reported code |
| Haiku 5.5 triage (flagged claims only, ~30%) | Reads the claim, the rule evidence and the payer's manual plus bulletins. Returns a strict `TriageResult`: plain-English fix and section-level policy citation. **Advisory: never changes the predicted status or code.** |
| Human-in-the-loop | Streamlit queue sorted by risk × $. Approve, Override (reason required) or Hold, saved to `outputs/review_log.csv`. Nothing is auto-submitted or auto-edited. |

**Out of scope (v1)**
- Predicting the 61 opaque D99 denials ("contact payer" / "under review"). No signal; counted as misses.
- LLM on rule-clean claims, or LLM overriding rule verdicts. Costs more, can't be audited, no evidence it helps.
- LLM generating the rule config from manuals. v2: AI proposes a rule diff when a bulletin arrives, a human approves.
- Auto-correcting or submitting claims, EDI 837/835, payer or aggregator APIs, database, auth, deployment.
- Unbilled-visit detection (891 patient/service-days in EVV with no claim). A v2 revenue idea.
- Rate validation, agency analytics, ML model training. Rules are more auditable than a model on rule-generated data.

## 1. Folder and file structure
```
resonance/
├── CLAUDE.md  PLAN.md  DECISIONS.md  README.md  requirements.txt
├── app.py                    # Streamlit HITL review queue + eval tab
├── data/                     # provided, READ-ONLY
├── splits/dev_eval_split.csv # frozen claim_id → dev|eval (committed)
├── src/
│   ├── __init__.py
│   ├── loader.py      # load + normalize (payer aliases, whitespace/case, mixed dates),
│   │                  # dedupe history, EVV → verified minutes per (patient, service, date),
│   │                  # payer docs split into citable sections
│   ├── rules.py       # PAYER_RULES config (with policy refs), one check per code,
│   │                  # stateful replay, PRECEDENCE, RuleHit/RuleVerdict (Pydantic)
│   ├── llm_triage.py  # TriageResult schema, prompt builder, Haiku call, .cache/, cost estimate
│   ├── evaluator.py   # make/freeze split, metrics, confusion matrix, --check-targets
│   └── pipeline.py    # CLI: load → rules → gate → triage → outputs/ + predictions.csv
├── tests/
│   ├── conftest.py          # tiny hand-built fixtures (no dependency on data/)
│   ├── test_loader.py
│   ├── test_rules.py        # pass + fail case for every rule, boundaries, precedence
│   ├── test_llm_triage.py   # fake client: no network, $0
│   └── test_app.py          # streamlit AppTest headless smoke test
├── predictions.csv          # deliverable (claim_id,status,denial_code)
├── outputs/                 # gitignored: results.csv, metrics.json, review_log.csv
└── .cache/                  # gitignored: LLM responses keyed by claim_id + prompt hash
```

## 2. Data flow
```
 data/*.csv + data/payers/*.md (read-only)
        │
        ▼
 loader.py ── normalize · dedupe · EVV daily verified minutes · doc sections
        │
        ▼
╔══════════════════════════════════════════════════════════════╗
║ 1  DETERMINISTIC RULES  (rules.py)   100% of claims · $0     ║
║    stateless : D01 D03 D04 D07 D08 D09 D10                   ║
║    stateful  : D02 D05 D06   (replay in submitted_date order)║
║    → RuleHits[code, evidence, policy_ref] → PRECEDENCE       ║
║    → predicted status + code   ◄── authoritative             ║
╚═══════════════╤══════════════════════════════════════════════╝
                │ gate: any hit, OR review flag
                │ (inferred rule · corrected claim · pending EVV)
        ┌───────┴──────────────┐
   no hits/flags          flagged (~30%)
        │                      ▼
     LOW risk     ╔═════════════════════════════════════════╗
    (no LLM)      ║ 2  HAIKU 5.5 TRIAGE  (llm_triage.py)    ║
        │         ║  in : claim + RuleHits + payer manual   ║
        │         ║       & bulletins (cached prefix)       ║
        │         ║  out: TriageResult (strict Pydantic)    ║
        │         ║  guard: parse fail · conf < 0.75 ·      ║
        │         ║  citation not in whitelist · code ≠     ║
        │         ║  rule code → requires_human_review=True ║
        │         ╚════════════════╤════════════════════════╝
        └──────────────┬───────────┘
                       ▼
╔══════════════════════════════════════════════════════════════╗
║ 3  HUMAN-IN-THE-LOOP  (app.py)                               ║
║    queue by risk × $ · evidence · quoted policy · fix        ║
║    Approve / Override(reason) / Hold → outputs/review_log    ║
║    never auto-submits, never edits claims                    ║
╚══════════════════════════════════════════════════════════════╝
 Side path: claims_history → evaluator.py (dev/eval) → metrics.json → app "Eval" tab
```

## 3. Dev/eval split and target metrics
**Split.** Dedupe the history to 3,830 claims, then a **70/30 split stratified by `payer_id × outcome`** (outcome = PAID or the denial code), seed 42: about 2,681 dev and 1,149 eval claims, roughly 330 of them denials.
- Frozen in `splits/dev_eval_split.csv` before any rule code is written.
- Stateful rules replay the **full** chronology (state needs every prior claim). The split decides only which claims are **scored** and which ones precedence is tuned on.
- **Eval is run once**, after the rules are frozen.

**Honesty note.** The read-only inspection looked at the whole history. Rules come from the payer documents; only the precedence order and the undocumented Summit rule were learned from data. Both are tuned on dev only.

**Metrics** ("denied" is the positive class):

| Metric | Definition | Target |
|---|---|---|
| Precision | flagged-and-denied ÷ flagged | **≥ 0.95** |
| Recall | flagged-and-denied ÷ denied | **≥ 0.90** (ceiling ~0.94: 61 opaque D99s) |
| False-positive rate | paid claims flagged ÷ paid claims | **≤ 2%** |
| Code accuracy | exact code among correctly flagged denials | **≥ 0.90** |

Each is also broken down by payer and by code, with a confusion matrix.

**LLM checks** (40-claim dev sample, about $0.02): 100% schema-valid (fallback counts as valid) · citation in whitelist ≥ 95% · `predicted_denial_reason` agrees with rule code ≥ 90% · cites the bulletin, not the base manual, on every bulletin-governed claim.

**Estimated API cost** (Haiku 5.5: $0.10/M input, $0.50/M output): about 2.1k cached prefix + 0.4k dynamic input + 0.3–0.6k output ≈ **$0.0004–0.0006 per call**.
- ~30% flagged: **≈ $0.15 per 1,000 claims**.
- Worst case, every claim triaged: **≈ $0.55 per 1,000**.
- All 546 claims to check: **≈ $0.10**.

The 15-claim pilot replaces these estimates with measured `usage`.

## 4. Implementation slices
Each slice ends with **one command that exits 0 on pass**. The next slice starts only after it passes and is committed.

**Slice 1: loader and frozen split**
- Build: normalize payer/service/modifier, parse both date formats, dedupe 32 repeated rows, aggregate EVV to verified minutes per (patient, service, clock-in date), split docs into citable sections, write `splits/dev_eval_split.csv`.
- Verify: `pytest -q tests/test_loader.py && python -m src.evaluator --split-report`. Asserts 3,830 / 546 / 5,076 / 780 rows, 0 unmapped payers, 0 unparsed dates, every stratum within ±1 claim of 30% in eval.

**Slice 2: rules engine and backtest**
- Build: `PAYER_RULES` with policy refs, one function per code returning a `RuleHit`, stateful replay, `PRECEDENCE` from dev co-occurrence, `results.csv` + `metrics.json`.
- Verify: `pytest -q tests/test_rules.py && python -m src.evaluator --rules-only --split dev --check-targets`. Fails if any target is missed. After freezing, run `--split eval` once and record it in DECISIONS.md.

**Slice 3: Haiku triage and pipeline**
- Build: `TriageResult` (`risk_level`, `predicted_denial_reason`, `cited_policy_source`, `suggested_fix`, `confidence`, `requires_human_review`), `client.messages.parse(output_format=TriageResult)`, citation whitelist, `.cache/`, `--limit` (default 20), cost estimate plus confirmation above the limit.
- Verify: `pytest -q tests/test_llm_triage.py && python -m src.pipeline --limit 15`. Tests use a fake client (valid → parsed; malformed → review; confidence 0.6 → review; bad citation → review; cache hit → no call). The live run prints tokens and $; a second run must show **15/15 cache hits, $0.00**.

**Slice 4: HITL UI and deliverables**
- Build: `app.py` (KPI row, filterable queue, claim detail with evidence + quoted policy + fix, Approve/Override/Hold → `review_log.csv`, Eval tab), `predictions.csv`, README.
- Verify: `pytest -q tests/test_app.py && python -m src.pipeline --rules-only --all --out predictions.csv`. AppTest renders headlessly and an Approve click writes a log row; `predictions.csv` has 546 unique ids, status in {paid, denied}, and a code exactly when denied.

## 5. Risks and edge cases
R1, R2 and the advisory-only LLM role are confirmed. The rest are proposed defaults.

| # | Risk / edge case | Decision |
|---|---|---|
| R1 | **Undocumented Summit "amendment 3"** (whole hours, DOS ≥ 2026-07-01) | Encode as D10, cited "inferred from claim history, confirm with Summit contract"; **always route to human review** |
| R2 | **Label noise**: same remark coded D10 (35) and D99 (12); 61 opaque D99s | Report raw **and** normalized metrics: amendment-D99 counts as D10; opaque D99 excluded from code accuracy, kept in recall |
| R3 | **Stateful rules need earlier claims' outcomes** | History: actual outcomes. To-check: history actuals plus *predicted* outcomes of earlier unsubmitted claims. Ties on `submitted_date` broken by `claim_id`; check against the 12 D02 misses |
| R4 | **Several rules hit one claim** | `PRECEDENCE` from dev co-occurrence (inspection: D01/D09 beat D07/D08/D02, which beat D03). All hits stay visible in the UI |
| R5 | **14 corrected claims (frequency 7), no history examples** | Never treat as duplicates; re-run all checks; always human review |
| R6 | **`manual_edit_pending` EVV** | Unverified, so D01 (history: 33 of 33). Fix: hold until the aggregator accepts |
| R7 | **Boundary interpretations** | "Within 30 days" = lag ≤ 30; "from 1 Sept" = on or after; overnight visit → clock-in date; 8-minute rule Northwind only. Each gets a boundary test |
| R8 | **LLM hallucination or drift** | Citation must match a whitelisted section; LLM code ≠ rule code → review; the LLM never changes the verdict |
| R9 | **Cost runaway** | `--limit 20` default; estimate and explicit approval before 546 claims or the history; cache everything |
| R10 | **Eval contamination** from the full-data inspection | Freeze split now, tune on dev only, run eval once, disclose in DECISIONS.md |

## Execution protocol
For each slice, in order: implement → run its verify command → fix until it exits 0 (never weaken a test) → append numbers to `DECISIONS.md` → commit `feat(slice N): …` → only then start the next slice. No LLM run over all 546 claims or the history without a printed estimate and explicit approval.
