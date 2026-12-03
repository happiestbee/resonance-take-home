# CLAUDE.md — Exchange4Health Pre-Submission Claims Assistant

## Project Goal & Constraints
Timeboxed (2–4 hour) prototype for **Exchange4Health**, a US home care back-office platform.
- **Target user:** Home care agency billing teams reviewing claims before submission.
- **Core goal:** Predict likely denials on unsubmitted claims using EVV visit records, authorizations, and payer manuals/bulletins, and recommend concrete fixes for human review.
- **Scope rule:** Focus deeply on the highest-impact denial drivers revealed by the historical data rather than trying to handle every edge case. Keep the codebase small, flat, and easy to explain in a 10-minute demo.

## Data Rules
- Synthetic data lives in `data/` (historical claims with outcomes, unsubmitted claims, EVV visits, authorizations, payer manuals, and bulletins).
- **Treat `data/` as strictly read-only.** Never modify raw data files or use external/real patient data.
- Split historical claims into a stratified **dev/eval split** before writing rules or prompts so we can measure precision, recall, and false positives honestly.

## Architecture: Deterministic Rules vs. AI
Maintain a clean, auditable boundary:
1. **Deterministic Rules (`src/rules.py`) — runs first on 100% of claims**
   - Handle all structured checks in plain Python: schema validation, EVV-to-claim reconciliation (units, duration, dates, clock-in/out), authorization limits/windows, duplicates, and explicit numeric/date rules.
   - Fast, $0 runtime cost, unit-tested, 100% reproducible.
2. **AI Triage (`src/llm_triage.py`) — invoked selectively**
   - Use **`claude-haiku-5-5`** for all per-claim runtime API calls.
   - Reserve the LLM strictly for unstructured ambiguity: interpreting payer manuals vs. superseding bulletins, evaluating messy notes, or generating plain-English fix guidance with policy citations.
   - Enforce **strict Pydantic structured outputs**: `risk_level` (`HIGH`|`MEDIUM`|`LOW`), `predicted_denial_reason`, `cited_policy_source`, `suggested_fix`, `confidence` (`0.0–1.0`), and `requires_human_review` (`bool`).
   - If parsing fails or `confidence < 0.75`, default to `requires_human_review = True`.
3. **Human-in-the-Loop (HITL)**
   - Never auto-submit or silently edit claims. Surface recommendations and citations for a billing specialist to approve or override.

## API Budget & Safety Guardrails ($40 Credit Limit)
- Rely on the shell's `ANTHROPIC_API_KEY` environment variable. Never hardcode, log, or commit API keys.
- Every LLM runner must accept `--limit N` (default `20`).
- **Never** run LLM calls over all ~3,800 historical claims or all ~550 unsubmitted claims without first printing an estimated token/dollar cost and getting my explicit approval.
- Cache LLM responses locally in `.cache/` (keyed by claim ID + prompt/rule hash) so repeat runs and the live demo cost $0 and work offline.

## Engineering & Testing Standards
- **Stack:** Python 3.11+, `pandas`, `pydantic`, `anthropic`, `pytest`, `streamlit`.
- **Simplicity:** Flat `src/` layout (`loader.py`, `rules.py`, `llm_triage.py`, `evaluator.py`, `pipeline.py`) plus root `app.py`. No databases, ORMs, or heavy frameworks.
- **Verification:** Every deterministic rule and Pydantic schema must have `pytest` tests (pass + fail cases). Never alter or weaken a failing test to make it pass.
- **Decision log:** Append major scope choices, rules-vs-AI boundaries, and evaluation numbers to `DECISIONS.md` as we go.

## Commands (run inside the `.venv`: `source .venv/bin/activate`)
- Tests: `pytest -q`
- Data check + frozen split: `python -m src.evaluator --split-report`
- Rules backtest: `python -m src.evaluator --rules-only --split dev --check-targets` (`--split eval` is a one-time run; it refuses to repeat without `--allow-eval-rerun`)
- AI triage scored on past claims: `python -m src.evaluator --llm --split dev --limit 40 --check-targets` (~$0.02, cached; same `--dry-run` / `--approve-cost` guards)
- Predictions, rules only, $0: `python -m src.pipeline --rules-only --all --out predictions.csv`
- Sample pipeline with Haiku triage: `python -m src.pipeline --limit 15` (`--dry-run` prints the estimate only; more than 50 live calls need `--approve-cost`)
- Demo UI: `streamlit run app.py`