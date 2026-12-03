"""Deterministic denial rules. Runs first on 100% of claims; $0, reproducible, unit-tested.

One function per denial code. Each returns a `RuleHit` (code, evidence, policy citation) or None.
Stateless rules look only at the claim, its EVV day and its authorization. Stateful rules
(D02 authorization drawdown, D05 duplicates, D06 Harbor daily cap) need earlier claims, so claims
are replayed in submission order. The payer reports ONE code per claim, so `PRECEDENCE` picks it.

Payer terms live in `PAYER_RULES` (with the manual section that justifies each), not in the check functions.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from src.loader import DataPack

# --- payer terms, each tied to the manual section or bulletin it comes from ---------------------

@dataclass(frozen=True)
class PayerRules:
    payer_id: str
    name: str
    rounding: Literal["8_minute", "floor"]        # minutes -> billable units
    filing_days: int | None                       # None = no timely filing limit
    filing_override: tuple[date, int, str] | None  # (DOS on/after, days, bulletin ref)
    daily_max_units: int | None
    required_modifier: dict[str, str]             # service -> modifier every claim must carry
    weekend_modifier: tuple[str, date, str, str] | None  # (service, DOS on/after, modifier, bulletin ref)
    whole_hours_from: date | None                 # inferred contract rule (units must be a multiple of 4)
    refs: dict[str, str]                          # rule key -> citable section id


PAYER_RULES: dict[str, PayerRules] = {
    "PY01": PayerRules(
        payer_id="PY01", name="Northwind Health Plan", rounding="8_minute",
        filing_days=30, filing_override=(date(2026, 8, 1), 45, "PY01 bulletin 2026-07"),
        daily_max_units=None, required_modifier={}, weekend_modifier=None, whole_hours_from=None,
        refs={"evv": "PY01 manual §4.2", "units": "PY01 manual §4.3", "auth": "PY01 manual §4.5",
              "filing": "PY01 manual §6.1", "duplicate": "PY01 manual §6.4"},
    ),
    "PY02": PayerRules(
        payer_id="PY02", name="Harbor Medicaid Plan", rounding="floor",
        filing_days=None, filing_override=None, daily_max_units=32,
        required_modifier={"T1019": "U2"},
        weekend_modifier=("T1019", date(2026, 9, 1), "U3", "PY02 bulletin 2026-08"),
        whole_hours_from=None,
        refs={"evv": "PY02 manual: Visit verification", "units": "PY02 manual: Visit verification",
              "auth": "PY02 manual: Authorizations", "modifier": "PY02 manual: Modifiers",
              "daily": "PY02 manual: Daily maximum", "duplicate": "PY02 manual: Duplicates"},
    ),
    "PY03": PayerRules(
        payer_id="PY03", name="Summit Care Partners", rounding="floor",
        filing_days=60, filing_override=None, daily_max_units=None, required_modifier={},
        weekend_modifier=None, whole_hours_from=date(2026, 7, 1),
        refs={"evv": "PY03 manual §9.1", "units": "PY03 manual §9.1", "auth": "PY03 manual §9.2",
              "filing": "PY03 manual §9.3", "duplicate": "PY03 manual §9.4",
              "contract": "PY03 manual §9.5"},
    ),
}

# Order in which colliding hits are resolved to the single code the payer reports.
# Each payer adjudicates in its own order, learned from DEV claims only (no pairwise contradiction
# within any payer; a single global order is impossible because D03>D05>D06>D02>D03 would cycle
# across payers). Examples: Northwind and Harbor check units-vs-EVV (D09) before authorization,
# Summit checks authorization (D07/D08) and its whole-hour contract rule (D10) before D09.
# Pairs that never co-occurred on dev (e.g. D04 vs D07) keep a default placement; every list
# holds all 10 codes so a code that does not apply to a payer simply never fires.
PRECEDENCE: dict[str, list[str]] = {
    "PY01": ["D01", "D09", "D07", "D08", "D02", "D03", "D05", "D04", "D06", "D10"],
    "PY02": ["D01", "D09", "D07", "D08", "D04", "D05", "D06", "D02", "D03", "D10"],
    "PY03": ["D01", "D07", "D08", "D10", "D09", "D02", "D03", "D05", "D04", "D06"],
}

# The evidence behind PRECEDENCE: (reported, also-fired) pairs seen on DEV claims where two or more rules
# fired and the payer reported one of them. `src.evaluator.precedence_evidence` recomputes this and a test
# checks it still matches the data and never contradicts PRECEDENCE. Because a payer checks in one fixed
# order, a chain of observations also counts (Summit D10>D09 and D09>D03 imply D10>D03).
OBSERVED_PAIRS: dict[str, frozenset[tuple[str, str]]] = {
    "PY01": frozenset({("D01", "D03"), ("D01", "D08"), ("D02", "D03"), ("D03", "D05"), ("D07", "D03"), ("D08", "D03"),
                       ("D09", "D02"), ("D09", "D03"), ("D09", "D05"), ("D09", "D07"), ("D09", "D08")}),
    "PY02": frozenset({("D01", "D04"), ("D01", "D06"), ("D01", "D07"), ("D01", "D08"), ("D04", "D06"), ("D05", "D06"),
                       ("D06", "D02"), ("D07", "D06"), ("D08", "D02"), ("D09", "D02"), ("D09", "D04"), ("D09", "D06"),
                       ("D09", "D07")}),
    "PY03": frozenset({("D01", "D02"), ("D01", "D03"), ("D01", "D10"), ("D02", "D03"), ("D07", "D03"), ("D07", "D09"),
                       ("D07", "D10"), ("D08", "D02"), ("D08", "D03"), ("D08", "D09"), ("D09", "D02"), ("D09", "D03"),
                       ("D10", "D05"), ("D10", "D09")}),
}


def supported_order(pairs: frozenset[tuple[str, str]] | set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Every (before, after) order the evidence supports, directly or through a chain (transitive closure)."""
    closure = set(pairs)
    while True:
        extra = {(a, d) for a, b in closure for c, d in closure if b == c and a != d} - closure
        if not extra:
            return closure
        closure |= extra


SUPPORTED_ORDER = {payer: supported_order(pairs) for payer, pairs in OBSERVED_PAIRS.items()}


def untested_precedence(hits: list["RuleHit"], payer_id: str) -> list[str]:
    """Other fired codes whose order against the reported code no past claim supports. The claim is denied
    either way; only WHICH code the payer reports rests on PRECEDENCE's default placement."""
    if len({h.code for h in hits}) < 2:
        return []
    code = pick_code(hits, payer_id)
    return sorted({h.code for h in hits} - {code} - {b for a, b in SUPPORTED_ORDER[payer_id] if a == code})


NEEDS_REVIEW_FLAGS = ("inferred_rule", "corrected_claim", "pending_evv", "untested_precedence")

# What each flag means for the person reviewing the claim (shown in the app).
FLAG_MESSAGES = {
    "inferred_rule": "Inferred rule: not in any published policy; confirm with the payer contract.",
    "corrected_claim": "Corrected claim (frequency 7): a person should confirm it fixes the original.",
    "pending_evv": "An EVV visit is manual_edit_pending: not verified until the aggregator accepts it.",
    "untested_precedence": "Several rules fired and no past claim shows which one this payer reports first. The claim "
                           "is denied either way, but the payer may report one of the other codes; fix every hit.",
}


class RuleHit(BaseModel):
    code: str
    rule: str
    evidence: str
    policy_ref: str
    inferred: bool = False


class RuleVerdict(BaseModel):
    claim_id: str
    source: str                              # "history" | "to_check"
    predicted_status: Literal["paid", "denied"]
    predicted_code: str                      # "" when paid
    hits: list[RuleHit]
    review_flags: list[str]

    @property
    def needs_llm(self) -> bool:
        """The gate for AI triage: any rule hit, or any reason a human should look."""
        return bool(self.hits or self.review_flags)


# --- context and state -------------------------------------------------------------------------

@dataclass
class Context:
    evv: dict[tuple[str, str, date], dict]     # (patient, service, clock-in date) -> aggregated EVV day
    auths: dict[str, dict]

    @classmethod
    def from_pack(cls, pack: DataPack) -> "Context":
        evv = {(r["patient_id"], r["service_code"], r["dos"].date()): r for r in pack.evv_days.to_dict("records")}
        return cls(evv=evv, auths={r["auth_id"]: r for r in pack.auths.to_dict("records")})


@dataclass
class State:
    auth_used: dict[str, int]
    paid_day: dict[tuple[str, date], int]      # (patient, DOS) -> units already paid that day
    seen: set[tuple[str, str, str, date]]      # (payer, patient, service, DOS) already submitted

    @classmethod
    def empty(cls) -> "State":
        return cls(auth_used={}, paid_day={}, seen=set())


def _dos(claim: dict) -> date:
    return claim["date_of_service"].date()


def evv_day(claim: dict, ctx: Context) -> dict | None:
    return ctx.evv.get((claim["patient_id"], claim["service_code"], _dos(claim)))


def supported_units(verified_minutes: int, rounding: str) -> int:
    """Units that verified minutes support: whole 15-minute units, plus 1 for a remainder of 8+
    minutes under Northwind's 8-minute rule."""
    full, rem = divmod(verified_minutes, 15)
    return full + (1 if rounding == "8_minute" and rem >= 8 else 0)


# --- stateless rules ---------------------------------------------------------------------------

def rule_d01(claim: dict, ctx: Context, p: PayerRules) -> RuleHit | None:
    day = evv_day(claim, ctx)
    if day is not None and day["any_verified"]:
        return None
    why = "no EVV visit" if day is None else f"EVV visit(s) not verified ({day['statuses']})"
    return RuleHit(code="D01", rule="verified EVV required",
                   evidence=f"{why} for {claim['patient_id']} {claim['service_code']} on {_dos(claim)}",
                   policy_ref=p.refs["evv"])


def rule_d09(claim: dict, ctx: Context, p: PayerRules) -> RuleHit | None:
    day = evv_day(claim, ctx)
    if day is None or not day["any_verified"]:
        return None  # nothing verified: that is D01, not D09
    allowed = supported_units(int(day["verified_minutes"]), p.rounding)
    if claim["units"] <= allowed:
        return None
    rule = "8-minute rule" if p.rounding == "8_minute" else "whole 15-minute units only"
    return RuleHit(code="D09", rule="units exceed verified EVV time",
                   evidence=f"billed {claim['units']} units but {day['verified_minutes']} verified minutes "
                            f"support {allowed} ({rule})",
                   policy_ref=p.refs["units"])


def filing_limit(p: PayerRules, dos: date) -> tuple[int | None, str]:
    if p.filing_override and dos >= p.filing_override[0]:
        return p.filing_override[1], p.filing_override[2]
    return p.filing_days, p.refs.get("filing", "")


def rule_d03(claim: dict, ctx: Context, p: PayerRules) -> RuleHit | None:
    limit, ref = filing_limit(p, _dos(claim))
    if limit is None:
        return None
    lag = (claim["submitted_date"].date() - _dos(claim)).days
    if lag <= limit:
        return None
    return RuleHit(code="D03", rule="timely filing",
                   evidence=f"submitted {lag} days after the date of service; limit is {limit} days",
                   policy_ref=ref)


def rule_d07(claim: dict, ctx: Context, p: PayerRules) -> RuleHit | None:
    if claim["auth_id"]:
        return None
    return RuleHit(code="D07", rule="prior authorization number required",
                   evidence="claim carries no authorization number", policy_ref=p.refs["auth"])


def rule_d08(claim: dict, ctx: Context, p: PayerRules) -> RuleHit | None:
    if not claim["auth_id"]:
        return None  # missing is D07
    auth = ctx.auths.get(claim["auth_id"])
    if auth is None:
        problem = f"authorization {claim['auth_id']} does not exist"
    elif auth["patient_id"] != claim["patient_id"]:
        problem = f"{claim['auth_id']} belongs to patient {auth['patient_id']}, not {claim['patient_id']}"
    elif auth["service_code"] != claim["service_code"]:
        problem = f"{claim['auth_id']} covers {auth['service_code']}, not {claim['service_code']}"
    elif auth["payer_id"] != claim["payer_id"]:
        problem = f"{claim['auth_id']} was issued by {auth['payer_id']}, not {claim['payer_id']}"
    elif not (auth["start_date"].date() <= _dos(claim) <= auth["end_date"].date()):
        problem = (f"date of service {_dos(claim)} is outside {claim['auth_id']}'s window "
                   f"{auth['start_date'].date()} to {auth['end_date'].date()}")
    else:
        return None
    return RuleHit(code="D08", rule="authorization must match patient, service and date",
                   evidence=problem, policy_ref=p.refs["auth"])


def required_modifier(p: PayerRules, claim: dict) -> str | None:
    service = claim["service_code"]
    wanted = p.required_modifier.get(service)
    if p.weekend_modifier:
        w_service, w_from, w_mod, _ = p.weekend_modifier
        if service == w_service and _dos(claim) >= w_from and _dos(claim).weekday() >= 5:
            return w_mod
    return wanted


def rule_d04(claim: dict, ctx: Context, p: PayerRules) -> RuleHit | None:
    wanted = required_modifier(p, claim)
    if wanted is None or claim["modifier"] == wanted:
        return None
    ref = p.refs["modifier"]
    if p.weekend_modifier and wanted == p.weekend_modifier[2]:
        ref = p.weekend_modifier[3]  # the bulletin, not the base manual, governs weekend T1019
    return RuleHit(code="D04", rule="required modifier",
                   evidence=f"{claim['service_code']} on {_dos(claim)} ({_dos(claim):%A}) must carry "
                            f"modifier {wanted}, claim has '{claim['modifier'] or 'none'}'",
                   policy_ref=ref)


def rule_d10(claim: dict, ctx: Context, p: PayerRules) -> RuleHit | None:
    if p.whole_hours_from is None or _dos(claim) < p.whole_hours_from or claim["units"] % 4 == 0:
        return None
    return RuleHit(code="D10", rule="Summit whole-hour billing (Contract amendment 3, inferred)",
                   evidence=f"{claim['units']} units is not a whole number of hours (multiple of 4); "
                            "inferred from claim history, confirm with the Summit contract",
                   policy_ref=p.refs["contract"], inferred=True)


# --- stateful rules ----------------------------------------------------------------------------

def rule_d02(claim: dict, ctx: Context, p: PayerRules, state: State) -> RuleHit | None:
    auth = ctx.auths.get(claim["auth_id"]) if claim["auth_id"] else None
    if auth is None:
        return None
    used = state.auth_used.get(claim["auth_id"], 0)
    remaining = auth["units_authorized"] - used
    if claim["units"] <= remaining:
        return None
    return RuleHit(code="D02", rule="units exceed remaining authorization",
                   evidence=f"{claim['auth_id']} has {max(remaining, 0)} of {auth['units_authorized']} units "
                            f"left, claim bills {claim['units']}",
                   policy_ref=p.refs["auth"])


def rule_d05(claim: dict, ctx: Context, p: PayerRules, state: State) -> RuleHit | None:
    if claim["frequency_code"] == "7":
        return None  # corrected claims are processed in their own right
    key = (claim["payer_id"], claim["patient_id"], claim["service_code"], _dos(claim))
    if key not in state.seen:
        return None
    return RuleHit(code="D05", rule="duplicate claim",
                   evidence=f"a claim for {claim['patient_id']} {claim['service_code']} on {_dos(claim)} "
                            "was already submitted to this payer",
                   policy_ref=p.refs["duplicate"])


def rule_d06(claim: dict, ctx: Context, p: PayerRules, state: State) -> RuleHit | None:
    if p.daily_max_units is None:
        return None
    paid = state.paid_day.get((claim["patient_id"], _dos(claim)), 0)
    if paid + claim["units"] <= p.daily_max_units:
        return None
    return RuleHit(code="D06", rule="daily unit maximum",
                   evidence=f"{paid} units already paid on {_dos(claim)} + {claim['units']} billed = "
                            f"{paid + claim['units']} > {p.daily_max_units} per day",
                   policy_ref=p.refs["daily"])


STATELESS_RULES = [rule_d01, rule_d09, rule_d03, rule_d07, rule_d08, rule_d04, rule_d10]
STATEFUL_RULES = [rule_d02, rule_d05, rule_d06]


# --- evaluating and replaying claims ----------------------------------------------------------

def pick_code(hits: list[RuleHit], payer_id: str) -> str:
    """The single code the payer would report: the earliest code in that payer's PRECEDENCE."""
    codes = {h.code for h in hits}
    return next((c for c in PRECEDENCE[payer_id] if c in codes), "")


def evaluate_claim(claim: dict, ctx: Context, state: State, source: str = "to_check") -> RuleVerdict:
    p = PAYER_RULES[claim["payer_id"]]
    hits = [h for rule in STATELESS_RULES if (h := rule(claim, ctx, p))]
    hits += [h for rule in STATEFUL_RULES if (h := rule(claim, ctx, p, state))]
    hits.sort(key=lambda h: PRECEDENCE[p.payer_id].index(h.code))

    flags = []
    if any(h.inferred for h in hits):
        flags.append("inferred_rule")
    if claim["frequency_code"] == "7":
        flags.append("corrected_claim")
    day = evv_day(claim, ctx)
    if day is not None and "manual_edit_pending" in day["statuses"]:
        flags.append("pending_evv")
    if untested_precedence(hits, p.payer_id):
        flags.append("untested_precedence")

    code = pick_code(hits, p.payer_id)
    return RuleVerdict(claim_id=claim["claim_id"], source=source,
                       predicted_status="denied" if code else "paid", predicted_code=code,
                       hits=hits, review_flags=flags)


def _commit(claim: dict, paid: bool, state: State) -> None:
    """Record a claim in the running state once we know (or predict) whether it was paid."""
    if claim["frequency_code"] != "7":
        state.seen.add((claim["payer_id"], claim["patient_id"], claim["service_code"], _dos(claim)))
    if paid:
        if claim["auth_id"]:
            state.auth_used[claim["auth_id"]] = state.auth_used.get(claim["auth_id"], 0) + claim["units"]
        key = (claim["patient_id"], _dos(claim))
        state.paid_day[key] = state.paid_day.get(key, 0) + claim["units"]


def replay(pack: DataPack, actual_state: bool = True) -> list[RuleVerdict]:
    """Evaluate every claim (history and to_check together) in submission order.

    `actual_state=True`: a history claim's real outcome feeds the running state, as it would in
    production where earlier claims have already been adjudicated. Unsubmitted claims always feed
    the state with their *predicted* outcome. `actual_state=False` is the harsher free-running
    mode where predictions feed the state for every claim.
    """
    ctx = Context.from_pack(pack)
    hist = pack.history.assign(source="history")
    todo = pack.to_check.assign(source="to_check")
    cols = [c for c in todo.columns if c in hist.columns]
    both = pd.concat([hist[cols + ["status"]], todo[cols].assign(status="")], ignore_index=True)
    both = both.sort_values(["submitted_date", "claim_id"], kind="stable")

    state, verdicts = State.empty(), []
    for claim in both.to_dict("records"):
        verdict = evaluate_claim(claim, ctx, state, claim["source"])
        paid = (claim["status"] == "paid") if (actual_state and claim["source"] == "history") \
            else verdict.predicted_status == "paid"
        _commit(claim, paid, state)
        verdicts.append(verdict)
    return verdicts


def verdicts_frame(verdicts: list[RuleVerdict]) -> pd.DataFrame:
    return pd.DataFrame({
        "claim_id": [v.claim_id for v in verdicts],
        "source": [v.source for v in verdicts],
        "predicted_status": [v.predicted_status for v in verdicts],
        "predicted_code": [v.predicted_code for v in verdicts],
        "hit_codes": [",".join(h.code for h in v.hits) for v in verdicts],
        "review_flags": [",".join(v.review_flags) for v in verdicts],
    })
