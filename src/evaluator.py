"""Dev/eval split, data sanity checks and the rules backtest.

The split is made once, written to `splits/dev_eval_split.csv` and then frozen: later runs
load it and verify it still matches the history instead of regenerating it.

"Denied" is the positive class. Metrics are reported on RAW labels (exactly the payer's codes) and
NORMALIZED labels (Summit's "amendment 3" denials coded D99 are counted as D10, and opaque D99
denials such as "contact payer" are left out of code accuracy but still count against recall).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

from src.loader import DataPack, load_all
from src.rules import replay, verdicts_frame

ROOT = Path(__file__).resolve().parent.parent
SPLIT_PATH = ROOT / "splits" / "dev_eval_split.csv"
OUTPUT_DIR = ROOT / "outputs"
SEED = 42
EVAL_FRACTION = 0.30

TARGETS = {"precision": 0.95, "recall": 0.90, "false_positive_rate": 0.02, "code_accuracy": 0.90}

# Row counts and headline numbers of the data pack, as found by the read-only inspection.
EXPECTED = {
    "history_unique": 3830, "history_raw": 3862, "to_check": 546,
    "evv_visits": 5076, "auths": 780, "history_denied": 1099,
}


def make_split(history: pd.DataFrame, seed: int = SEED, eval_frac: float = EVAL_FRACTION) -> pd.DataFrame:
    """70/30 split stratified by payer_id x outcome (PAID or the denial code).

    Each stratum is shuffled with its own seeded RNG and gives round(30%) of its claims to eval,
    so every stratum lands within half a claim of the target ratio.
    """
    rows = []
    strata = history.assign(stratum=history["payer_id"] + "|" + history["outcome"]).groupby("stratum")
    for stratum, group in sorted(strata, key=lambda kv: kv[0]):
        ids = sorted(group["claim_id"])
        random.Random(f"{seed}|{stratum}").shuffle(ids)
        n_eval = int(len(ids) * eval_frac + 0.5)
        for i, claim_id in enumerate(ids):
            rows.append((claim_id, "eval" if i < n_eval else "dev"))
    split = pd.DataFrame(rows, columns=["claim_id", "split"])
    meta = history[["claim_id", "payer_id", "outcome"]]
    return split.merge(meta, on="claim_id").sort_values("claim_id").reset_index(drop=True)


def check_split(split: pd.DataFrame, history: pd.DataFrame, eval_frac: float = EVAL_FRACTION) -> list[str]:
    """Return a list of problems; an empty list means the split is valid."""
    problems = []
    if split["claim_id"].duplicated().any():
        problems.append("a claim appears in the split more than once")
    if set(split["claim_id"]) != set(history["claim_id"]):
        problems.append("split does not cover exactly the history claim_ids")
    if not set(split["split"]) <= {"dev", "eval"}:
        problems.append("split column must be 'dev' or 'eval'")
    for (payer, outcome), g in split.groupby(["payer_id", "outcome"]):
        n_eval = int((g["split"] == "eval").sum())
        if abs(n_eval - eval_frac * len(g)) > 1:
            problems.append(f"stratum {payer}|{outcome}: {n_eval}/{len(g)} in eval, target {eval_frac:.0%}")
    return problems


def data_sanity(pack: DataPack) -> list[str]:
    """Compare the loaded pack with the row counts found by the inspection."""
    actual = {
        "history_unique": len(pack.history), "history_raw": pack.history_rows_raw,
        "to_check": len(pack.to_check), "evv_visits": len(pack.evv_visits),
        "auths": len(pack.auths), "history_denied": int((pack.history["status"] == "denied").sum()),
    }
    problems = [f"{k}: expected {EXPECTED[k]}, got {v}" for k, v in actual.items() if v != EXPECTED[k]]
    for name, df in [("history", pack.history), ("to_check", pack.to_check)]:
        if df["payer_id"].isna().any():
            problems.append(f"{name}: unmapped payer")
        if df[["date_of_service", "submitted_date"]].isna().any().any():
            problems.append(f"{name}: unparsed date")
    return problems


def ensure_split(history: pd.DataFrame, path: Path = SPLIT_PATH) -> pd.DataFrame:
    """Load the frozen split, creating it only if it does not exist yet."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        make_split(history).to_csv(path, index=False)
        print(f"created frozen split at {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def split_report() -> int:
    pack = load_all()
    h = pack.history
    denied = h[h["status"] == "denied"]
    print("== data pack ==")
    print(f"history   {pack.history_rows_raw} raw rows -> {len(h)} unique claims ({pack.history_dups_removed} duplicate rows removed)")
    print(f"to_check  {len(pack.to_check)} claims | evv {len(pack.evv_visits)} visits "
          f"({len(pack.evv_days)} patient/service/days) | authorizations {len(pack.auths)}")
    print(f"policy    {len(pack.docs)} documents, {sum(len(d.sections) for d in pack.docs)} citable sections")
    print(f"history   denied {len(denied)} = {len(denied) / len(h):.1%}; "
          f"billed ${h['billed_amount'].sum():,.0f}, denied ${denied['billed_amount'].sum():,.0f}")
    print(f"payers    {sorted(h['payer_id'].unique())} (0 unmapped) | dates parsed: 0 failures")

    split = ensure_split(h)
    print("\n== dev/eval split (70/30 stratified by payer x outcome, seed 42) ==")
    for name, g in split.groupby("split"):
        d = (g["outcome"] != "PAID").sum()
        print(f"{name:5s} {len(g):5d} claims, {d:4d} denied ({d / len(g):.1%})")
    strata = split.groupby(["payer_id", "outcome"])["split"].agg(
        n="size", n_eval=lambda s: int((s == "eval").sum()))
    strata["deviation"] = (strata["n_eval"] - EVAL_FRACTION * strata["n"]).abs()
    print(f"strata    {len(strata)}; worst deviation from 30% eval = {strata['deviation'].max():.2f} claims")

    problems = data_sanity(pack) + check_split(split, h)
    if problems:
        print("\nFAIL")
        for p in problems:
            print(" -", p)
        return 1
    print("\nOK: row counts, payer mapping, date parsing and split all check out")
    return 0


# --- metrics ----------------------------------------------------------------------------------

def label_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the label views used for scoring: raw, normalized, and whether a denial is opaque."""
    out = df.copy()
    out["predicted"] = out["predicted_code"].replace("", "PAID")
    amendment = (out["outcome"] == "D99") & out["remark"].str.contains("amendment 3", case=False)
    out["actual_norm"] = out["outcome"].where(~amendment, "D10")
    out["opaque"] = (out["outcome"] == "D99") & ~amendment
    return out


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def compute_metrics(df: pd.DataFrame) -> dict:
    """df needs: outcome, remark, predicted_code, payer_id, billed_amount (one row per scored claim)."""
    d = label_columns(df)
    actual_denied, pred_denied = d["outcome"] != "PAID", d["predicted"] != "PAID"
    tp, fp = int((actual_denied & pred_denied).sum()), int((~actual_denied & pred_denied).sum())
    fn, tn = int((actual_denied & ~pred_denied).sum()), int((~actual_denied & ~pred_denied).sum())
    caught = d[actual_denied & pred_denied]
    scored = caught[~caught["opaque"]]
    metrics = {
        "claims": len(d), "denied": int(actual_denied.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
        "false_positive_rate": _ratio(fp, fp + tn),
        "code_accuracy_raw": _ratio(int((caught["predicted"] == caught["outcome"]).sum()), len(caught)),
        "code_accuracy": _ratio(int((scored["predicted"] == scored["actual_norm"]).sum()), len(scored)),
        "dollar_recall": _ratio(d.loc[actual_denied & pred_denied, "billed_amount"].sum(),
                                d.loc[actual_denied, "billed_amount"].sum()),
        "opaque_d99_denials": int((d["opaque"]).sum()),
        "recall_ceiling": _ratio(int(actual_denied.sum() - d["opaque"].sum()), int(actual_denied.sum())),
    }
    by_payer = {}
    for payer, g in d.groupby("payer_id"):
        ad, pdn = g["outcome"] != "PAID", g["predicted"] != "PAID"
        by_payer[payer] = {
            "claims": len(g), "denied": int(ad.sum()),
            "precision": _ratio(int((ad & pdn).sum()), int(pdn.sum())),
            "recall": _ratio(int((ad & pdn).sum()), int(ad.sum())),
            "false_positive_rate": _ratio(int((~ad & pdn).sum()), int((~ad).sum())),
        }
    by_code = {}
    for code in sorted((set(d["actual_norm"]) | set(d["predicted"])) - {"PAID"}):
        exact = int(((d["predicted"] == code) & (d["actual_norm"] == code)).sum())
        n_pred, n_actual = int((d["predicted"] == code).sum()), int((d["actual_norm"] == code).sum())
        by_code[code] = {"actual": n_actual, "predicted": n_pred, "exact": exact,
                         "precision": _ratio(exact, n_pred), "recall": _ratio(exact, n_actual)}
    confusion = {a: {p: int(n) for p, n in row.items() if n}
                 for a, row in pd.crosstab(d["outcome"], d["predicted"]).to_dict("index").items()}
    return {**metrics, "by_payer": by_payer, "by_code": by_code, "confusion_raw_actual_to_predicted": confusion}


def check_targets(metrics: dict) -> list[str]:
    failures = []
    for name, target in TARGETS.items():
        value = metrics[name]
        ok = value is not None and (value <= target if name == "false_positive_rate" else value >= target)
        if not ok:
            failures.append(f"{name} = {value}, target {'<=' if name == 'false_positive_rate' else '>='} {target}")
    return failures


def print_metrics(name: str, m: dict) -> None:
    print(f"\n== {name} ==")
    print(f"claims {m['claims']}  denied {m['denied']}  |  TP {m['tp']}  FP {m['fp']}  FN {m['fn']}  TN {m['tn']}")
    print(f"precision {m['precision']}   recall {m['recall']} (ceiling {m['recall_ceiling']}: "
          f"{m['opaque_d99_denials']} opaque D99)   false-positive rate {m['false_positive_rate']}")
    print(f"code accuracy: normalized {m['code_accuracy']} | raw {m['code_accuracy_raw']}   "
          f"denied-$ recall {m['dollar_recall']}")
    print("by payer: " + "; ".join(f"{p} P={v['precision']} R={v['recall']} FPR={v['false_positive_rate']} (n={v['claims']})"
                                   for p, v in m["by_payer"].items()))
    print("by code (normalized actual): " + "; ".join(
        f"{c} {v['exact']}/{v['actual']} caught, precision {v['precision']}" for c, v in m["by_code"].items()))


def run_backtest(split_name: str, check: bool, allow_rerun: bool) -> int:
    pack = load_all()
    split = ensure_split(pack.history)
    guard = OUTPUT_DIR / "metrics_eval.json"
    if split_name == "eval" and guard.exists() and not allow_rerun:
        print(f"refusing to re-run the eval split: {guard} already exists (eval is scored once). "
              "Use --allow-eval-rerun only if you are deliberately re-measuring.")
        return 2

    ids = set(split.loc[split["split"] == split_name, "claim_id"])
    history = pack.history[pack.history["claim_id"].isin(ids)][
        ["claim_id", "payer_id", "outcome", "remark", "billed_amount", "status"]]
    results, all_metrics = None, {}
    for mode, actual_state in (("production", True), ("free_running", False)):
        v = verdicts_frame(replay(pack, actual_state=actual_state))
        scored = history.merge(v[v["source"] == "history"], on="claim_id")
        all_metrics[mode] = compute_metrics(scored)
        if mode == "production":
            results = scored
    print(f"rules-only backtest on the {split_name.upper()} split "
          f"({len(ids)} claims; stateful rules replay the full chronology)")
    print_metrics("production state (earlier claims' real outcomes feed D02/D05/D06)", all_metrics["production"])
    print_metrics("free-running state (predictions feed the state; harsher)", all_metrics["free_running"])

    OUTPUT_DIR.mkdir(exist_ok=True)
    results.to_csv(OUTPUT_DIR / f"results_{split_name}.csv", index=False)
    (OUTPUT_DIR / f"metrics_{split_name}.json").write_text(json.dumps(all_metrics, indent=2))

    if check:
        failures = check_targets(all_metrics["production"])
        if failures:
            print("\nTARGETS MISSED:\n - " + "\n - ".join(failures))
            return 1
        print(f"\nTARGETS MET: {', '.join(f'{k} {v}' for k, v in TARGETS.items())}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.evaluator")
    ap.add_argument("--split-report", action="store_true", help="load data, verify counts, create/verify the frozen split")
    ap.add_argument("--rules-only", action="store_true", help="backtest the deterministic rules (no LLM, $0)")
    ap.add_argument("--split", choices=["dev", "eval"], default="dev", help="which claims to score (default dev)")
    ap.add_argument("--check-targets", action="store_true", help="exit 1 if any target metric is missed")
    ap.add_argument("--allow-eval-rerun", action="store_true", help="re-run the eval split after it was already scored")
    args = ap.parse_args(argv)
    if args.split_report:
        return split_report()
    if args.rules_only:
        return run_backtest(args.split, args.check_targets, args.allow_eval_rerun)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
