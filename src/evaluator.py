"""Dev/eval split, data sanity checks, and (from slice 2) the rules backtest.

The split is made once, written to `splits/dev_eval_split.csv` and then frozen: later runs
load it and verify it still matches the history instead of regenerating it.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

from src.loader import DataPack, load_all

SPLIT_PATH = Path(__file__).resolve().parent.parent / "splits" / "dev_eval_split.csv"
SEED = 42
EVAL_FRACTION = 0.30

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.evaluator")
    ap.add_argument("--split-report", action="store_true", help="load data, verify counts, create/verify the frozen split")
    args = ap.parse_args(argv)
    if args.split_report:
        return split_report()
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
