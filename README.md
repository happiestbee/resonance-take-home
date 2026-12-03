# Pre-submission claims assistant

A prototype for Exchange4Health's home-care billing teams. Before a claim goes to the payer, it predicts **whether the claim will be paid or denied, and which denial code the payer will report**. It shows the evidence and the policy behind each prediction and suggests a concrete fix for a billing specialist to approve or override. Nothing is ever submitted or edited automatically.

## The problem, and what good looks like

- **Who it's for:** the agency billing specialist who checks a batch of claims before it goes out. Today they meet a different rulebook for every payer, and they lose time and cash to denials they could have prevented.
- **The part of claims tackled:** prediction *before submission* on the 546 unsubmitted claims. Catching a denial before it happens saves a resubmission cycle (weeks of delay to cash). A denial explained only after the fact saves nothing.
- **What good looks like:**
  - Almost no false alarms, because each one delays a payable claim. Target: false-positive rate ≤ 2% and precision ≥ 95%.
  - Most preventable denials caught. Target: recall ≥ 90%.
  - The right code, so the fix is the right fix. Target: ≥ 90%.
  - Every flag explained with the payer's own words.
  - A person decides every flagged claim.
  - Running cost of cents per thousand claims.
- **Left out:** see [Not in v1](#not-in-v1).

## How it works (design sketch)

```
data/ (read-only) ──► loader ──► RULES (plain Python, all 546 claims, $0, unit-tested)
                                   │  EVV · units · timely filing · authorization · modifier · duplicates · daily cap
                                   │  → predicted status + ONE denial code (authoritative), with evidence and policy citation
                                   ▼  only flagged claims (~33%)
                                 HAIKU 5.5 TRIAGE (strict Pydantic output, cached in .cache/)
                                   │  → plain-English reason, one citable policy source, concrete fix, confidence
                                   │  guards force human review: failed call · confidence < 0.75 · bad citation ·
                                   ▼  disagrees with the rules · inferred rule · corrected claim · pending EVV · untested precedence
                                 REVIEW QUEUE (Streamlit): approve · override (reason required) · hold → review_log.csv
```

**Why this split.**
- **The rules decide.** In the history, structured checks reproduce every denial that has a visible cause, with almost no false alarms. They are cheap, instant and auditable.
- **The LLM does what rules can't:**
  - read the payer's manual and bulletins;
  - explain the problem in plain English;
  - pick the right citation (for example the Northwind *bulletin* over the base manual).
- **The LLM is advisory and can never change a prediction.** The evaluation below shows why: when Haiku and the rules disagreed on past claims, the payer sided with the rules every time.

**Data and context it needs:**
- **For the rules, per claim:**
  - the claim fields;
  - EVV visits for that patient, service and day (verified minutes only);
  - the authorization (window, units, patient and service);
  - every earlier claim, for duplicates, authorization drawdown and Harbor's daily cap.
- **For the AI:** the claim and the rules' findings, plus each payer's manual and bulletins and the denial-code list. That fixed text is about 4k tokens, sent as a cached prefix.

The full plan and risk decisions are in [PLAN.md](PLAN.md). Every choice and measured number is logged in [DECISIONS.md](DECISIONS.md).

## Run it

You need Python 3.11+. Put the provided data pack in `data/` (it is not committed).

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
pytest -q                                                    # 258 tests, no network, $0
python -m src.evaluator --split-report                       # verify the data and the frozen dev/eval split
python -m src.evaluator --rules-only --split dev --check-targets   # rules backtest (eval split: scored once)
python -m src.evaluator --llm --split dev --limit 40 --check-targets  # AI triage scored on past claims (~$0.02, cached)
python -m src.pipeline --rules-only --all --out predictions.csv    # predictions for all 546 claims, $0
python -m src.pipeline --limit 15                            # + Haiku triage for 15 flagged claims (needs ANTHROPIC_API_KEY)
streamlit run app.py                                         # the review queue; works offline from saved results
```

**Keys and spending:**
- The API key is read from the shell's `ANTHROPIC_API_KEY` and is never stored.
- Every AI runner takes `--limit`, which defaults to 20.
- A cost estimate is printed before any call (`--dry-run` stops there).
- More than 50 live calls need `--approve-cost`.
- Every response is cached in `.cache/`, so repeat runs and the demo cost $0 and work offline.

## Results

**Rules, on past claims with known outcomes.**
- Claims were split 70/30, stratified by payer × outcome (seed 42), and the split was frozen before any rule was written.
- "Denied" is the positive class.
- The payer-specific claim order was tuned on dev only. **Eval was scored once.**

| | claims | denied | precision | recall | false-positive rate | code accuracy |
|---|---|---|---|---|---|---|
| dev | 2,679 | 767 | 0.9986 | 0.9439 | 0.0005 | 1.00 (0.989 raw) |
| **eval (held out)** | 1,151 | 332 | **1.0** | **0.9458** | **0.0** | **1.00 (0.987 raw)** |

- **Recall stops at ~94.5% on purpose.** 5.5% of denials are coded D99 with remarks like "contact payer" and have no visible cause. Every other denial in the held-out set was caught.
- "Code accuracy" counts Summit's "amendment 3" denials as D10 even where the payer coded them D99. The raw figure is the strict one.
- **Read this honestly.** The data are synthetic and their outcomes follow rules much like these, so these scores are an upper bound for real payers, not a forecast.

**AI triage, scored against the payers' actual decisions.**
- **The sample:**
  - 40 past flagged claims from dev, with bulletin-governed and multi-rule claims picked first;
  - the model never sees the outcome.
- **What it got right:**
  - 40/40 valid structured results;
  - 40/40 real citations;
  - cited the bulletin on 4/4 bulletin-governed claims;
  - agreed with the rules on 37/40.
- **When the two disagreed (3 claims), the payer sided with the rules 3 times.** The AI's code matched the payer on 36/40 claims; the rules' code did on 39/40. The AI's confidence averaged 0.86 when it was right and 0.68 when it was wrong. Every disagreement was routed to a person.
- **On the unsubmitted queue:**
  - all 181 flagged claims were triaged, with 0 failures and 0 invalid citations;
  - Haiku disagreed with the rules on 11, all Summit's inferred D10 rule, and 6 of those are a code order the history directly confirms. They go to a person.
- **Cost:** about $0.0005 per claim, roughly **$0.16 per 1,000 claims** at the 33% flagged rate. Total API spend for the whole project is about $0.12.

**Predictions** ([predictions.csv](predictions.csv)): the rules predict 169 of the 546 unsubmitted claims will be denied ($17.8k at risk). By code: D01 28, D02 13, D03 26, D04 2, D05 27, D06 18, D07 9, D08 5, D09 24, D10 17.

## Assumptions

- **Each payer adjudicates in its own order, learned from dev data.**
  - Northwind and Harbor check units against EVV before authorization.
  - Summit checks authorization and its whole-hour rule first.
  - Where no past claim (directly or through a chain) shows the order between the reported code and another code that fired, the claim is flagged `untested_precedence`. There are 3 such unsubmitted claims. They are denied either way, but the payer might report the other code.
- **Bulletins apply by date of service:**
  - Northwind's 45-day filing limit from 1 Aug 2026;
  - Harbor's U3 weekend modifier from 1 Sep 2026.
  
  "Within 30 days" means up to and including day 30.
- **Summit's "Contract amendment 3: whole hours"** (units must be a multiple of 4, from 1 Jul 2026) appears only in denial remarks, never in a document. It is encoded as an *inferred* rule and always goes to a person.
- **EVV:**
  - a visit belongs to its clock-in date, and same-day visits add together;
  - only `verified` EVV counts; `rejected` and `manual_edit_pending` do not;
  - Northwind rounds with the 8-minute rule; the other payers bill whole units only.
- **Authorizations, duplicates and Harbor's daily cap depend on earlier claims.** Claims are replayed in submission order (ties broken by claim id), mixing history with the unsubmitted claims, so a prediction can depend on another claim's *predicted* outcome.
- **Corrected claims (frequency 7)** are never treated as duplicates and always go to a person. The history has no examples of them.

## Demo path (about 10 minutes)

1. **Problem (1 min):** the 546 claims, 169 predicted denials, $17.8k at risk. These are the KPI tiles on the Review queue tab. The batch overview below them shows which denial reasons hold the money and why claims need a person.
2. **A denial with a fix (2 min).** The top of the queue is the highest risk × dollars. Open it to show the rules verdict, the evidence (for example verified minutes against billed units), the quoted policy, then the AI's plain-English reason, its fix and its citation.
3. **Where a person matters (2 min):**
   - a Summit D10 claim (inferred rule, AI disagrees);
   - a corrected claim;
   - a `manual_edit_pending` EVV hold;
   - an `untested_precedence` claim.
   
   Then override one with a reason and show `outputs/review_log.csv`.
4. **Does it work? (3 min)** On the "How well does it work?" tab:
   - eval scored once, recall capped by the opaque D99s;
   - the AI evaluation: when it disagreed, the payer sided with the rules.
5. **How I built it with AI (2 min):** see below.

## Not in v1

- Predicting the unpredictable D99s.
- Using the LLM on clean claims, or letting it override the rules.
- Generating rules automatically from new bulletins.
- Correcting or submitting claims.
- EDI or real payer connections.
- Detecting care that was delivered but never billed (891 patient-days in EVV have no claim).

## What I'd do next

1. **Shadow mode first.** Run it beside the billing team on real batches without acting on it. Measure how often specialists accept the recommendation, and how often a predicted-paid claim is later denied. Those two numbers, not the synthetic backtest, decide whether it goes live.
2. **Close the loop with remittances.** Match each prediction to the payer's actual response (the 835 remittance file) to get a live precision and recall per payer. Every override with its reason becomes a labelled example.
3. **Keep the rules current with AI and a human sign-off.** When a payer issues a bulletin, the LLM drafts the rule change, for example a new `filing_override`, plus a test. A person approves it, and the backtest must still pass.
4. **Monitor for drift.** Alert when a payer's denial mix shifts or a new remark text appears, as the Summit "amendment 3" denials did. That is how undocumented rules show up.
5. **Teach the AI the payer's order.** Put the learned precedence into the cached prompt and re-measure the disagreements with the evaluation harness (~$0.02 per run).

## How AI was used

**Tools.** Built with Claude Code (Opus 5.5 and Sonnet 5.5). Claude Haiku 5.5 runs per claim at runtime.

**How its work was checked:**
- a read-only inspection of the data before any design;
- a frozen split and a one-shot eval;
- tests with a pass and a fail case for every rule and schema: 258 tests, none weakened to make them pass;
- screenshots of the running app in a headless browser, to check the layout itself (tests only check content);
- an evaluation of the AI against real outcomes;
- reading the model's outputs by hand.

**Things that went wrong and were caught:**
- A single global precedence order was impossible: it would cycle across payers.
- The prompt depended on the order documents were loaded, which defeated caching. A determinism test found it.
- Cost estimates were 45% and then 20% low. They were recalibrated on measured usage.
- The model flagged "needs review" inconsistently, which is why code-side guards, not the model, decide that.
- Harder claims failed validation because Haiku 5.5's hidden reasoning counts toward `max_tokens`. One diagnostic call found it; the cap was raised, and failures now record their cause and cost.
- A reason typed in the review form carried over to the next claim opened. It was fixed, and the new test was confirmed to fail against the old code.

Details are in DECISIONS.md.
