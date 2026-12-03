# Demo: about 10 minutes

## Before the session
- Run it on your own laptop. It needs no network and no API key: the AI notes come from `.cache/`.
  ```bash
  source .venv/bin/activate
  pytest -q                  # 258 passed
  streamlit run app.py       # http://localhost:8501
  ```
- Clear practice decisions so the log starts empty: `rm -f outputs/review_log.csv`.
- Open the app once before you present, so the first load is not on stage.
- Keep `DECISIONS.md` and `docs/design.png` open in other tabs.

## Script

To open a claim, type its id into **Open a claim**, below the table. Use the sidebar **Show** filter to switch between "Needs review", "Predicted denials" and "All claims".

### 1. The problem (1 min)
Use the **Review queue** tab. The tiles show:
- **546** claims;
- **169** predicted denials;
- **$17.8k** at risk;
- **181** for a person.

Open **Batch overview**. It shows which denial reasons hold the money and why claims need a person.

Then the design in one line, from `docs/design.png`: *rules decide, AI explains, a person approves*.

### 2. A denial with a clear fix (2 min): **C020215**
This claim is first in the queue (Harbor, $219.60).
- **The rules say:** D06, the daily cap. It bills 36 units, and Harbor allows 32 per member per day.
- **Evidence on file:** 544 verified EVV minutes, which supports all 36 units. The cap is the only problem.
- **Policy:** quoted from Harbor's manual.
- **The AI:**
  - gives the same code, at confidence 0.95;
  - writes a plain-English reason;
  - suggests a concrete fix;
  - cites a real section.

### 3. Where a person matters (3 min)
| Claim | What it shows |
|---|---|
| **C019757** (Summit) | **The AI disagrees.** The rules say D10, Summit's whole-hour rule. It was *inferred* from denial remarks and appears in no document. The AI reads the claim as D09 (units above EVV time), at confidence 0.60. The history shows Summit reports D10 when both fire, so the rules keep the prediction. The disagreement is shown, and a person decides. |
| **C021703** (Harbor) | **Untested order.** D09, D05 and D06 all fire. No past claim shows how Harbor orders D09 against D05. The claim is denied either way, but the payer may report the other code. |
| **C021017** (Summit) | **EVV visit pending** (`manual_edit_pending`). It is treated as unverified, so D01. The fix is to hold the claim until the aggregator accepts the edit. |
| **C021797** (Harbor) | **Corrected claim** (frequency 7, replacing C007413). The history has no examples, so a corrected claim is never treated as a duplicate and always goes to a person. |

Then **override** one of them:
1. Enter initials.
2. Type a reason. Without one, the override is refused.
3. Show that the decision appears in `outputs/review_log.csv`, and that nothing was edited or submitted.

### 4. Does it work? (3 min)
Use the **How well does it work?** tab.
- **Held-out claims, scored once:**
  - precision 100%;
  - recall 94.6%;
  - 0 false alarms.
- **Recall stops at the ceiling.** Every miss is an opaque D99 ("contact payer") with no visible cause.
- **The AI on 40 past claims:**
  - 40/40 real citations;
  - 4/4 cited the bulletin.
- **When the AI disagreed with the rules (3 claims), the payer sided with the rules every time.** That is why the AI is advisory.
- **Be honest about the limits.** The data are synthetic, so these scores are an upper bound, not a forecast. Shadow mode on real batches is the first next step.

### 5. How it was built with AI (1 min)
- **The process:** CLAUDE.md held the guardrails. The plan was agreed first, then built in four slices, each tested and committed.
- **What went wrong and was caught:** the hidden-reasoning token cap, a prompt that defeated caching, and a reason carried over between claims. All are in the README.
- **Cost:** about $0.12 of API spend in total.

## If something goes wrong
- **Port in use:** `streamlit run app.py --server.port 8502`.
- **Blank queue or errors after a change:** `python -m src.pipeline --rules-only --all`. It rebuilds the queue for $0, and cached AI notes are re-attached.
- **No laptop or no Python:** show `docs/design.png` and `predictions.csv`, and walk through the numbers in the README.
