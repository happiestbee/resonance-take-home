# Pre-submission claims assistant

A prototype for Exchange4Health's home-care billing teams. Before a claim goes to the payer, it predicts **whether the claim will be paid or denied, and which denial code the payer will report**, shows the evidence and the policy behind that, and suggests a concrete fix for a billing specialist to approve or override. Nothing is ever submitted or edited automatically.

**Tackled:** denial prediction on the 546 unsubmitted claims. **Left out:** see [Not in v1](#not-in-v1).

## How it works

```
data/ (read-only) ──► loader ──► RULES (plain Python, all 546 claims, $0, unit-tested)
                                   │  EVV · units · timely filing · authorization · modifier · duplicates · daily cap
                                   │  → predicted status + ONE denial code (authoritative), with evidence and policy citation
                                   ▼  only flagged claims (~33%)
                                 HAIKU 5.5 TRIAGE (strict Pydantic output, cached in .cache/)
                                   │  → plain-English reason, one citable policy source, concrete fix, confidence
                                   │  guards force human review: parse failure · confidence < 0.75 · bad citation ·
                                   ▼  disagrees with the rules · inferred rule · corrected claim · pending EVV
                                 REVIEW QUEUE (Streamlit): approve · override (reason required) · hold → review_log.csv
```

**Why this split.** In the history, structured checks reproduce every denial that has a visible cause, with almost no false alarms. They are cheap, instant and auditable, so they decide. The LLM does what rules can't: read the payer's manual and bulletins, explain in plain English, and pick the right citation (for example the Northwind *bulletin* over the base manual). It is advisory and can never change a prediction.

The full plan, folder structure and risk decisions are in [PLAN.md](PLAN.md); every choice and measured number is logged in [DECISIONS.md](DECISIONS.md).

## Run it

Python 3.11+. Put the provided data pack in `data/` (it is not committed).

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
pytest -q                                                    # 210 tests, no network, $0
python -m src.evaluator --split-report                       # verify the data and the frozen dev/eval split
python -m src.evaluator --rules-only --split dev --check-targets   # backtest (add --split eval once, at the end)
python -m src.pipeline --rules-only --all --out predictions.csv    # predictions for all 546 claims, $0
python -m src.pipeline --limit 15                            # + Haiku triage for 15 flagged claims (needs ANTHROPIC_API_KEY)
streamlit run app.py                                         # the review queue; works offline from saved results
```

The API key is read from the shell's `ANTHROPIC_API_KEY` and never stored. `--limit` defaults to 20, a cost estimate is printed before any call, more than 50 live calls need `--approve-cost`, and every response is cached in `.cache/`, so repeat runs and the demo cost $0 and work offline.

## Results

Past claims with known outcomes, split 70/30 stratified by payer × outcome (seed 42, frozen before any rule was written). "Denied" is the positive class. The payer-specific claim order was tuned on dev only; **eval was scored once**.

| | claims | denied | precision | recall | false-positive rate | code accuracy |
|---|---|---|---|---|---|---|
| dev | 2,679 | 767 | 0.9986 | 0.9439 | 0.0005 | 1.00 (0.989 raw) |
| **eval (held out)** | 1,151 | 332 | **1.0** | **0.9458** | **0.0** | **1.00 (0.987 raw)** |

- **Recall stops at ~94.5% on purpose:** 5.5% of denials are coded D99 with remarks like "contact payer", with no visible cause. Every other denial in the held-out set was caught.
- "Code accuracy" counts Summit's "amendment 3" denials as D10 even where the payer coded them D99; the raw figure is the strict one.
- **Read this honestly:** the data are synthetic and their outcomes follow rules much like these, so these scores are an upper bound for real payers, not a forecast.
- **AI triage, all 181 flagged claims:** 0 failures, 0 invalid citations, **$0.089 in total** (about $0.0005 per claim, roughly $0.16 per 1,000 claims at the observed 33% flagged rate). A person is asked to review 133 of the 181. Haiku disagreed with the rules on 11 claims, all Summit's inferred D10 rule, where it preferred a documented rule that also fired; the rules' order is learned from history, which the model does not see.

On the 546 unsubmitted claims the rules predict 169 denials ($17.8k at risk): D01 28, D02 13, D03 26, D04 2, D05 27, D06 18, D07 9, D08 5, D09 24, D10 17.

## Assumptions

- Each payer adjudicates in its own order, learned from dev data: Northwind and Harbor check units-vs-EVV before authorization; Summit checks authorization and its whole-hour rule first. Pairs that never co-occurred in dev use a default order.
- Bulletins apply by **date of service**: Northwind's 45-day filing from 1 Aug 2026; Harbor's U3 weekend modifier from 1 Sep 2026. "Within 30 days" means up to and including day 30.
- **Summit's "Contract amendment 3: whole hours"** (units must be a multiple of 4, from 1 Jul 2026) appears only in denial remarks, in no document. It is encoded as an *inferred* rule and always goes to a person.
- A visit belongs to the clock-in date; same-day visits add together; only `verified` EVV counts (`rejected` and `manual_edit_pending` do not). Northwind rounds with the 8-minute rule, the others bill whole units only.
- Authorizations, duplicates and Harbor's daily cap depend on earlier claims, so claims are replayed in submission order (ties by claim id), mixing history with the unsubmitted claims. A prediction can therefore depend on another claim's *predicted* outcome.
- Corrected claims (frequency 7) are never treated as duplicates and always go to a person; there are no examples of them in the history.

## Not in v1

Predicting the unpredictable D99s · using the LLM on clean claims or letting it override the rules · generating rules automatically from new bulletins (the natural v2: AI proposes a rule change, a person approves it) · correcting or submitting claims · EDI/real payer connections · detecting care that was delivered but never billed (891 patient-days in EVV have no claim).

## How AI was used

Built with Claude Code (Opus 5.5 and Sonnet 5.5); Claude Haiku 5.5 runs per claim at runtime. Checks on its work: a read-only data inspection before any design; a frozen split and a one-shot eval; tests with a pass and a fail case for every rule and schema (210, none weakened to pass); and reading the model's outputs by hand. Things that went wrong and were caught: a single global precedence order was impossible (it would cycle across payers); a cache-prefix bug where the prompt depended on document load order (found by a determinism test); a first cost estimate about 45% too low (recalibrated on measured usage); and the model flagging "needs review" inconsistently, which is why code-side guards, not the model, decide that. Details in DECISIONS.md.
