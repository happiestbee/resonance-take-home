"""Rule tests: a pass case and a fail case for every denial code, plus boundaries, precedence,
stateful replay, the Pydantic schemas and the backtest metric math. Hand-built data only."""
from datetime import date

import pandas as pd
import pytest
from pydantic import ValidationError

from src.evaluator import check_targets, compute_metrics, label_columns
from src.loader import DATA_DIR, DataPack, all_sections, load_policy_docs
from src.rules import (FLAG_MESSAGES, NEEDS_REVIEW_FLAGS, OBSERVED_PAIRS, PAYER_RULES, PRECEDENCE, SUPPORTED_ORDER,
                       Context, RuleHit, RuleVerdict, State, evaluate_claim, filing_limit, pick_code, replay,
                       required_modifier, rule_d01, rule_d02, rule_d03, rule_d04, rule_d05, rule_d06, rule_d07,
                       rule_d08, rule_d09, rule_d10, supported_order, supported_units, untested_precedence)

D = pd.Timestamp
P1, P2, P3 = PAYER_RULES["PY01"], PAYER_RULES["PY02"], PAYER_RULES["PY03"]
ALL_CODES = {"D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09", "D10"}


def claim(**kw):
    base = dict(claim_id="C1", payer_id="PY01", patient_id="PT1", service_code="T1019",
                date_of_service=D("2026-07-01"), submitted_date=D("2026-07-05"), units=8, auth_id="AUTH1",
                modifier="", frequency_code="1")
    return {**base, **kw}


def evv_row(minutes=120, verified=True, statuses="verified"):
    return {"any_verified": verified, "verified_minutes": minutes if verified else 0, "statuses": statuses}


def auth_row(**kw):
    base = dict(auth_id="AUTH1", patient_id="PT1", payer_id="PY01", service_code="T1019",
                start_date=D("2026-06-01"), end_date=D("2026-08-31"), units_authorized=216)
    return {**base, **kw}


def ctx(evv=None, auths=None, c=None):
    c = c or claim()
    key = (c["patient_id"], c["service_code"], c["date_of_service"].date())
    return Context(evv={key: evv} if evv else {}, auths={"AUTH1": auth_row()} if auths is None else auths)


# --- D01: verified EVV ---------------------------------------------------------------------------

def test_d01_passes_with_a_verified_visit():
    assert rule_d01(claim(), ctx(evv_row()), P1) is None


def test_d01_fires_when_there_is_no_evv_at_all():
    hit = rule_d01(claim(), ctx(), P1)
    assert hit.code == "D01" and "no EVV visit" in hit.evidence and hit.policy_ref == "PY01 manual §4.2"


@pytest.mark.parametrize("status", ["rejected", "manual_edit_pending"])
def test_d01_fires_when_the_only_visits_are_unverified(status):
    hit = rule_d01(claim(), ctx(evv_row(verified=False, statuses=status)), P1)
    assert hit.code == "D01" and status in hit.evidence


def test_d01_passes_for_the_same_patient_on_another_service_only_if_service_matches():
    other_service = Context(evv={("PT1", "T1005", date(2026, 7, 1)): evv_row()}, auths={})
    assert rule_d01(claim(service_code="T1019"), other_service, P1).code == "D01"


# --- D09: units vs verified time (Northwind 8-minute rule, others floor) -----------------------------

@pytest.mark.parametrize("minutes,rounding,expected", [
    (127, "8_minute", 8), (128, "8_minute", 9), (120, "8_minute", 8), (135, "8_minute", 9),
    (128, "floor", 8), (134, "floor", 8), (135, "floor", 9), (14, "floor", 0), (7, "8_minute", 0), (8, "8_minute", 1)])
def test_supported_units(minutes, rounding, expected):
    assert supported_units(minutes, rounding) == expected


def test_d09_northwind_allows_the_extra_unit_at_eight_leftover_minutes():
    assert rule_d09(claim(units=9), ctx(evv_row(128)), P1) is None


def test_d09_northwind_rejects_the_extra_unit_at_seven_leftover_minutes():
    hit = rule_d09(claim(units=9), ctx(evv_row(127)), P1)
    assert hit.code == "D09" and "support 8" in hit.evidence and "8-minute rule" in hit.evidence


@pytest.mark.parametrize("payer,rules", [("PY02", P2), ("PY03", P3)])
def test_d09_harbor_and_summit_bill_whole_units_only(payer, rules):
    c = claim(payer_id=payer, units=9)
    assert rule_d09(c, ctx(evv_row(128), c=c), rules).code == "D09"          # 128 min = 8 whole units
    assert rule_d09(claim(payer_id=payer, units=8), ctx(evv_row(128)), rules) is None


def test_d09_does_not_fire_without_verified_time_that_is_d01():
    assert rule_d09(claim(units=40), ctx(), P1) is None
    assert rule_d09(claim(units=40), ctx(evv_row(verified=False, statuses="rejected")), P1) is None


# --- D03: timely filing --------------------------------------------------------------------------

def lag_claim(dos, lag, payer="PY01"):
    d = D(dos)
    return claim(payer_id=payer, date_of_service=d, submitted_date=d + pd.Timedelta(days=lag))


def test_d03_northwind_before_august_is_30_days():
    assert rule_d03(lag_claim("2026-07-31", 30), ctx(), P1) is None
    assert rule_d03(lag_claim("2026-07-31", 31), ctx(), P1).code == "D03"


def test_d03_northwind_bulletin_extends_to_45_days_from_1_august_by_date_of_service():
    assert rule_d03(lag_claim("2026-08-01", 31), ctx(), P1) is None        # would be late under the old 30
    assert rule_d03(lag_claim("2026-08-01", 45), ctx(), P1) is None
    hit = rule_d03(lag_claim("2026-08-01", 46), ctx(), P1)
    assert hit.code == "D03" and hit.policy_ref == "PY01 bulletin 2026-07" and "45" in hit.evidence


def test_d03_the_day_before_the_bulletin_still_uses_the_manual_limit():
    assert rule_d03(lag_claim("2026-07-31", 31), ctx(), P1).policy_ref == "PY01 manual §6.1"
    assert filing_limit(P1, date(2026, 7, 31)) == (30, "PY01 manual §6.1")
    assert filing_limit(P1, date(2026, 8, 1)) == (45, "PY01 bulletin 2026-07")


def test_d03_summit_is_60_days():
    assert rule_d03(lag_claim("2026-07-01", 60, "PY03"), ctx(), P3) is None
    assert rule_d03(lag_claim("2026-07-01", 61, "PY03"), ctx(), P3).code == "D03"


def test_d03_harbor_has_no_filing_limit():
    assert rule_d03(lag_claim("2026-07-01", 400, "PY02"), ctx(), P2) is None


# --- D07 / D08: authorization ------------------------------------------------------------------

def test_d07_missing_auth_number():
    assert rule_d07(claim(auth_id="X"), ctx(), P1) is None
    assert rule_d07(claim(auth_id=""), ctx(), P1).code == "D07"


def test_d08_passes_for_a_matching_authorization_including_window_edges():
    assert rule_d08(claim(), ctx(), P1) is None
    assert rule_d08(claim(date_of_service=D("2026-06-01")), ctx(c=claim(date_of_service=D("2026-06-01"))), P1) is None
    assert rule_d08(claim(date_of_service=D("2026-08-31")), ctx(), P1) is None


@pytest.mark.parametrize("override,words", [
    (dict(patient_id="PT9"), "belongs to patient"),
    (dict(service_code="T1005"), "covers T1019"),
    (dict(payer_id="PY02"), "issued by PY01"),
    (dict(date_of_service=D("2026-05-31")), "outside"),
    (dict(date_of_service=D("2026-09-01")), "outside"),
])
def test_d08_fires_on_any_mismatch(override, words):
    hit = rule_d08(claim(**override), ctx(), P1)
    assert hit.code == "D08" and words in hit.evidence


def test_d08_fires_for_an_authorization_that_does_not_exist_and_not_for_a_blank_one():
    assert "does not exist" in rule_d08(claim(auth_id="AUTH404"), ctx(), P1).evidence
    assert rule_d08(claim(auth_id=""), ctx(), P1) is None                  # blank is D07


# --- D04: Harbor modifier ------------------------------------------------------------------------

WEEKDAY_PRE, WEEKEND_PRE = D("2026-08-26"), D("2026-08-29")       # Wed, Sat before the 1 Sep bulletin
WEEKDAY_POST, SAT_POST, SUN_POST = D("2026-09-02"), D("2026-09-05"), D("2026-09-06")   # Wed, Sat, Sun


def test_the_weekend_dates_used_in_these_tests_really_are_weekends():
    assert [x.weekday() for x in (WEEKDAY_PRE, WEEKEND_PRE, WEEKDAY_POST, SAT_POST, SUN_POST)] == [2, 5, 2, 5, 6]


def harbor(dos, modifier, service="T1019"):
    return claim(payer_id="PY02", service_code=service, date_of_service=dos, modifier=modifier)


@pytest.mark.parametrize("dos", [WEEKDAY_PRE, WEEKDAY_POST, WEEKEND_PRE])
def test_d04_u2_is_correct_on_weekdays_and_on_weekends_before_the_bulletin(dos):
    assert rule_d04(harbor(dos, "U2"), ctx(), P2) is None


@pytest.mark.parametrize("dos", [SAT_POST, SUN_POST])
def test_d04_weekend_t1019_from_1_september_needs_u3(dos):
    assert rule_d04(harbor(dos, "U3"), ctx(), P2) is None
    hit = rule_d04(harbor(dos, "U2"), ctx(), P2)
    assert hit.code == "D04" and hit.policy_ref == "PY02 bulletin 2026-08" and "must carry modifier U3" in hit.evidence


@pytest.mark.parametrize("dos", [WEEKDAY_PRE, WEEKDAY_POST, WEEKEND_PRE])
def test_d04_u3_is_invalid_on_weekdays_and_before_the_bulletin(dos):
    assert rule_d04(harbor(dos, "U3"), ctx(), P2).code == "D04"


@pytest.mark.parametrize("modifier", ["", "U1"])
def test_d04_blank_or_wrong_modifier_fails(modifier):
    hit = rule_d04(harbor(WEEKDAY_POST, modifier), ctx(), P2)
    assert hit.code == "D04" and hit.policy_ref == "PY02 manual: Modifiers"


def test_d04_only_applies_to_harbor_t1019():
    assert rule_d04(harbor(WEEKDAY_POST, "", service="T1005"), ctx(), P2) is None
    assert rule_d04(claim(payer_id="PY01", modifier=""), ctx(), P1) is None
    assert rule_d04(claim(payer_id="PY03", modifier=""), ctx(), P3) is None
    assert required_modifier(P1, claim()) is None


# --- D10: Summit whole hours (inferred) ----------------------------------------------------------

def summit(units, dos="2026-07-01"):
    return claim(payer_id="PY03", units=units, date_of_service=D(dos))


def test_d10_whole_hours_pass_and_fractional_hours_fail_from_1_july():
    assert rule_d10(summit(8), ctx(), P3) is None
    hit = rule_d10(summit(9), ctx(), P3)
    assert hit.code == "D10" and hit.inferred and hit.policy_ref == "PY03 manual §9.5"
    assert "confirm with the Summit contract" in hit.evidence


def test_d10_does_not_apply_before_1_july_or_to_other_payers():
    assert rule_d10(summit(9, "2026-06-30"), ctx(), P3) is None
    assert rule_d10(claim(units=9), ctx(), P1) is None
    assert rule_d10(claim(payer_id="PY02", units=9), ctx(), P2) is None


def test_d10_hits_are_always_flagged_for_human_review():
    v = evaluate_claim(summit(9), ctx(evv_row(135), c=summit(9)), State.empty())
    assert "D10" in [h.code for h in v.hits] and "inferred_rule" in v.review_flags


# --- stateful rules: D02, D05, D06 ---------------------------------------------------------------

def test_d02_units_up_to_the_remaining_balance_pass_and_one_more_fails():
    state = State(auth_used={"AUTH1": 200}, paid_day={}, seen=set())
    assert rule_d02(claim(units=16), ctx(), P1, state) is None             # exactly the 16 remaining
    hit = rule_d02(claim(units=17), ctx(), P1, state)
    assert hit.code == "D02" and "16 of 216" in hit.evidence


def test_d02_exhausted_authorization_never_goes_negative_in_the_evidence():
    state = State(auth_used={"AUTH1": 230}, paid_day={}, seen=set())
    assert "0 of 216" in rule_d02(claim(units=1), ctx(), P1, state).evidence


def test_d02_ignores_claims_without_a_known_authorization():
    assert rule_d02(claim(auth_id=""), ctx(), P1, State.empty()) is None
    assert rule_d02(claim(auth_id="AUTH404"), ctx(), P1, State.empty()) is None


def test_d05_second_claim_for_the_same_patient_service_date_and_payer_is_a_duplicate():
    c = claim()
    seen = {("PY01", "PT1", "T1019", date(2026, 7, 1))}
    state = State(auth_used={}, paid_day={}, seen=seen)
    assert rule_d05(c, ctx(), P1, State.empty()) is None
    assert rule_d05(c, ctx(), P1, state).code == "D05"
    assert rule_d05(claim(service_code="T1005"), ctx(), P1, state) is None
    assert rule_d05(claim(date_of_service=D("2026-07-02")), ctx(), P1, state) is None
    assert rule_d05(claim(payer_id="PY02"), ctx(), P2, state) is None


def test_d05_a_corrected_claim_frequency_7_is_not_a_duplicate():
    state = State(auth_used={}, paid_day={}, seen={("PY01", "PT1", "T1019", date(2026, 7, 1))})
    assert rule_d05(claim(frequency_code="7"), ctx(), P1, state) is None


def test_d06_harbor_caps_a_member_at_32_units_a_day_across_services():
    state = State(auth_used={}, paid_day={("PT1", date(2026, 7, 1)): 24}, seen=set())
    assert rule_d06(harbor(D("2026-07-01"), "U2"), ctx(), P2, state) is None          # 24 + 8 = 32
    hit = rule_d06(claim(payer_id="PY02", units=9), ctx(), P2, state)
    assert hit.code == "D06" and "33 > 32" in hit.evidence


def test_d06_is_per_member_and_per_day_and_harbor_only():
    state = State(auth_used={}, paid_day={("PT1", date(2026, 7, 1)): 30}, seen=set())
    assert rule_d06(claim(payer_id="PY02", patient_id="PT2", units=9), ctx(), P2, state) is None
    assert rule_d06(claim(payer_id="PY02", date_of_service=D("2026-07-02"), units=9), ctx(), P2, state) is None
    assert rule_d06(claim(units=9), ctx(), P1, state) is None


# --- precedence -----------------------------------------------------------------------------------

@pytest.mark.parametrize("payer", ["PY01", "PY02", "PY03"])
def test_every_payer_precedence_lists_each_code_exactly_once(payer):
    assert sorted(PRECEDENCE[payer]) == sorted(ALL_CODES) and PRECEDENCE[payer][0] == "D01"


def hits(*codes):
    return [RuleHit(code=c, rule="r", evidence="e", policy_ref="p") for c in codes]


@pytest.mark.parametrize("payer,codes,winner", [
    ("PY01", ["D07", "D09"], "D09"), ("PY02", ["D08", "D09"], "D09"),         # units check comes first
    ("PY03", ["D07", "D09"], "D07"), ("PY03", ["D08", "D09"], "D08"),         # Summit checks authorization first
    ("PY03", ["D09", "D10"], "D10"), ("PY03", ["D05", "D10"], "D10"),
    ("PY02", ["D02", "D06"], "D06"), ("PY02", ["D04", "D06"], "D04"), ("PY02", ["D05", "D06"], "D05"),
    ("PY01", ["D03", "D05"], "D03"), ("PY01", ["D02", "D03"], "D02"),
    ("PY01", ["D01", "D03", "D08"], "D01"), ("PY03", ["D01", "D02"], "D01")])
def test_pick_code_follows_each_payers_order(payer, codes, winner):
    assert pick_code(hits(*codes), payer) == winner


def test_pick_code_with_no_hits_is_empty_meaning_paid():
    assert pick_code([], "PY01") == ""


@pytest.mark.parametrize("payer", ["PY01", "PY02", "PY03"])
def test_every_observed_precedence_pair_agrees_with_the_payers_order(payer):
    order = PRECEDENCE[payer]
    contradictions = [(w, l) for w, l in OBSERVED_PAIRS[payer] if order.index(w) > order.index(l)]
    assert OBSERVED_PAIRS[payer] and contradictions == []


def test_supported_order_follows_chains_of_evidence():
    assert supported_order({("A", "B"), ("B", "C"), ("C", "D")}) >= {("A", "C"), ("A", "D"), ("B", "D")}
    assert ("C", "A") not in supported_order({("A", "B"), ("B", "C")})                 # never reversed
    assert ("D10", "D03") in SUPPORTED_ORDER["PY03"]                                    # Summit: D10>D09, D09>D03


@pytest.mark.parametrize("payer,codes,untested", [
    ("PY02", ["D08", "D06"], ["D06"]),            # never seen together on dev: D08 wins by default placement only
    ("PY02", ["D09", "D05"], ["D05"]),
    ("PY03", ["D03", "D05"], ["D05"]),
    ("PY03", ["D10", "D09"], []),                 # seen directly on dev
    ("PY03", ["D10", "D03"], []),                 # implied by a chain
    ("PY01", ["D09", "D07", "D03"], []),
    ("PY01", ["D09"], []), ("PY01", [], [])])
def test_untested_precedence_names_the_codes_without_evidence(payer, codes, untested):
    assert untested_precedence(hits(*codes), payer) == untested


def test_evaluate_claim_reports_one_code_and_keeps_every_hit_visible():
    c = claim(units=9, auth_id="", date_of_service=D("2026-07-01"), submitted_date=D("2026-09-30"))
    v = evaluate_claim(c, ctx(evv_row(127), c=c), State.empty())
    assert v.predicted_status == "denied" and v.predicted_code == "D09"      # Northwind: D09 before D07 and D03
    assert [h.code for h in v.hits] == ["D09", "D07", "D03"]


def test_a_clean_claim_is_predicted_paid_with_no_flags():
    v = evaluate_claim(claim(), ctx(evv_row()), State.empty())
    assert (v.predicted_status, v.predicted_code, v.hits, v.review_flags) == ("paid", "", [], [])
    assert not v.needs_llm


# --- review flags -----------------------------------------------------------------------------------

def test_corrected_claims_and_pending_evv_are_flagged_even_when_nothing_fires():
    corrected = evaluate_claim(claim(frequency_code="7"), ctx(evv_row()), State.empty())
    assert corrected.predicted_status == "paid" and corrected.review_flags == ["corrected_claim"] and corrected.needs_llm
    pending = evaluate_claim(claim(), ctx(evv_row(verified=False, statuses="manual_edit_pending")), State.empty())
    assert pending.predicted_code == "D01" and pending.review_flags == ["pending_evv"]


def test_a_code_chosen_without_precedence_evidence_is_flagged_but_still_denied():
    c = claim(payer_id="PY02", units=9, modifier="U2")                        # Harbor floors 127 min to 8 units: D09
    state = State.empty()
    state.seen.add(("PY02", "PT1", "T1019", date(2026, 7, 1)))                # billed before: D05
    v = evaluate_claim(c, ctx(evv_row(127), auths={"AUTH1": auth_row(payer_id="PY02")}, c=c), state)
    assert [h.code for h in v.hits] == ["D09", "D05"] and v.predicted_code == "D09"
    assert v.review_flags == ["untested_precedence"] and v.predicted_status == "denied"


def test_a_code_chosen_with_precedence_evidence_is_not_flagged():
    c = claim(units=9, auth_id="")                                            # Northwind D09 over D07: seen on dev
    v = evaluate_claim(c, ctx(evv_row(127), c=c), State.empty())
    assert [h.code for h in v.hits] == ["D09", "D07"] and v.review_flags == []


def test_every_review_flag_has_a_message_for_the_reviewer():
    assert set(FLAG_MESSAGES) == set(NEEDS_REVIEW_FLAGS)


# --- Pydantic schemas ------------------------------------------------------------------------------

def test_rule_hit_schema_requires_its_fields_and_defaults_inferred_to_false():
    h = RuleHit(code="D01", rule="r", evidence="e", policy_ref="p")
    assert h.inferred is False
    with pytest.raises(ValidationError):
        RuleHit(code="D01", rule="r", evidence="e")                        # policy_ref is required


def test_rule_verdict_schema_rejects_an_unknown_status():
    ok = RuleVerdict(claim_id="C1", source="history", predicted_status="paid", predicted_code="",
                     hits=[], review_flags=[])
    assert ok.predicted_status == "paid"
    with pytest.raises(ValidationError):
        RuleVerdict(claim_id="C1", source="history", predicted_status="maybe", predicted_code="",
                    hits=[], review_flags=[])


# --- replay in submission order ---------------------------------------------------------------------

CLAIM_COLS = ["claim_id", "payer_id", "patient_id", "service_code", "date_of_service", "submitted_date",
              "units", "auth_id", "modifier", "frequency_code"]


def frame(rows, extra=()):
    return pd.DataFrame([{**claim(**r), **{k: r[k] for k in extra if k in r}} for r in rows],
                        columns=CLAIM_COLS + list(extra))


def mini_pack(history, to_check, cap=10, service="T1019", payer="PY01"):
    """History rows carry a `status`; every claim gets a verified EVV day long enough for its units."""
    hist, todo = frame(history, extra=("status", "outcome")), frame(to_check)
    both = pd.concat([hist, todo])
    evv = pd.DataFrame([dict(patient_id=r.patient_id, service_code=r.service_code, dos=r.date_of_service,
                             n_visits=1, minutes_all=900, verified_minutes=900, any_verified=True,
                             statuses="verified") for r in both.itertuples()]).drop_duplicates(
        ["patient_id", "service_code", "dos"])
    auths = pd.DataFrame([auth_row(units_authorized=cap, payer_id=payer, service_code=service)])
    return DataPack(history=hist, to_check=todo, evv_visits=pd.DataFrame(), evv_days=evv, auths=auths,
                    docs=[], history_rows_raw=len(hist), history_dups_removed=0)


def by_id(verdicts):
    return {v.claim_id: v for v in verdicts}


def hist_row(cid, day, sub, units, status, **kw):
    return dict(claim_id=cid, date_of_service=D(day), submitted_date=D(sub), units=units, status=status,
                outcome="PAID" if status == "paid" else "D99", **kw)


def test_replay_draws_authorization_down_in_submission_order_using_real_outcomes():
    pack = mini_pack([hist_row("A", "2026-07-01", "2026-07-02", 6, "paid"),
                      hist_row("B", "2026-07-02", "2026-07-03", 6, "paid")], [])
    v = by_id(replay(pack, actual_state=True))
    assert v["A"].predicted_status == "paid" and v["B"].predicted_code == "D02"


def test_replay_a_denied_claim_does_not_draw_down_the_authorization():
    pack = mini_pack([hist_row("A", "2026-07-01", "2026-07-02", 6, "denied"),
                      hist_row("B", "2026-07-02", "2026-07-03", 6, "paid")], [])
    assert by_id(replay(pack, actual_state=True))["B"].predicted_status == "paid"


def test_replay_free_running_state_uses_predictions_instead_of_real_outcomes():
    pack = mini_pack([hist_row("A", "2026-07-01", "2026-07-02", 6, "denied"),      # really denied, but we'd predict paid
                      hist_row("B", "2026-07-02", "2026-07-03", 6, "paid")], [])
    assert by_id(replay(pack, actual_state=False))["B"].predicted_code == "D02"


def test_replay_unsubmitted_claims_draw_down_with_their_predicted_outcome():
    pack = mini_pack([hist_row("B", "2026-07-02", "2026-07-10", 6, "paid")],
                     [dict(claim_id="A", date_of_service=D("2026-07-01"), submitted_date=D("2026-07-05"), units=6)])
    v = by_id(replay(pack, actual_state=True))
    assert v["A"].predicted_status == "paid" and v["A"].source == "to_check"
    assert v["B"].predicted_code == "D02" and v["B"].source == "history"


def test_replay_breaks_submission_date_ties_by_claim_id():
    pack = mini_pack([hist_row("B", "2026-07-02", "2026-07-03", 6, "paid"),
                      hist_row("A", "2026-07-01", "2026-07-03", 6, "paid")], [])
    v = by_id(replay(pack, actual_state=True))
    assert v["A"].predicted_status == "paid" and v["B"].predicted_code == "D02"


def test_replay_flags_a_resubmission_as_a_duplicate_whatever_happened_to_the_first_claim():
    pack = mini_pack([hist_row("A", "2026-07-01", "2026-07-02", 4, "denied"),
                      hist_row("B", "2026-07-01", "2026-07-03", 4, "paid")], [], cap=100)
    v = by_id(replay(pack, actual_state=True))
    assert v["A"].predicted_status == "paid" and v["B"].predicted_code == "D05"


def test_replay_corrected_claim_is_not_a_duplicate_of_its_original():
    pack = mini_pack([hist_row("A", "2026-07-01", "2026-07-02", 4, "denied")],
                     [dict(claim_id="Z", date_of_service=D("2026-07-01"), submitted_date=D("2026-07-09"),
                           units=4, frequency_code="7")], cap=100)
    z = by_id(replay(pack, actual_state=True))["Z"]
    assert "D05" not in [h.code for h in z.hits] and z.review_flags == ["corrected_claim"]


def test_replay_harbor_daily_cap_counts_paid_units_across_services():
    pack = mini_pack([hist_row("A", "2026-07-01", "2026-07-02", 24, "paid", service_code="T1005", payer_id="PY02"),
                      hist_row("B", "2026-07-01", "2026-07-03", 12, "paid", payer_id="PY02", modifier="U2")],
                     [], cap=1000, payer="PY02")
    pack.auths = pd.concat([pack.auths, pd.DataFrame([auth_row(auth_id="AUTH2", payer_id="PY02",
                                                              service_code="T1005", units_authorized=1000)])])
    pack.history.loc[pack.history["claim_id"] == "A", "auth_id"] = "AUTH2"
    v = by_id(replay(pack, actual_state=True))
    assert v["A"].predicted_status == "paid" and v["B"].predicted_code == "D06"


# --- policy references must exist in the real payer documents ----------------------------------------

@pytest.mark.skipif(not (DATA_DIR / "payers").exists(), reason="data/payers is not available")
def test_every_policy_reference_points_at_a_real_manual_section_or_bulletin():
    known = {s.source_id for s in all_sections(load_policy_docs(DATA_DIR / "payers"))}
    refs = set()
    for p in PAYER_RULES.values():
        refs |= set(p.refs.values())
        if p.filing_override:
            refs.add(p.filing_override[2])
        if p.weekend_modifier:
            refs.add(p.weekend_modifier[3])
    assert refs <= known, f"unknown policy references: {sorted(refs - known)}"


# --- backtest metric math -----------------------------------------------------------------------------

def scored(rows):
    return pd.DataFrame(rows, columns=["outcome", "remark", "predicted_code", "payer_id", "billed_amount"])


def test_label_columns_normalize_amendment_d99_and_flag_opaque_d99():
    d = label_columns(scored([("D99", "Contract amendment 3: services must be billed in whole hours", "D10", "PY03", 10),
                              ("D99", "Denied - contact payer", "", "PY01", 10),
                              ("D03", "late", "D03", "PY01", 10)]))
    assert d["actual_norm"].tolist() == ["D10", "D99", "D03"]
    assert d["opaque"].tolist() == [False, True, False]


def test_metrics_precision_recall_fpr_and_code_accuracy():
    m = compute_metrics(scored([
        ("D03", "r", "D03", "PY01", 100),        # TP, exact code
        ("D01", "r", "D09", "PY01", 100),        # TP, wrong code
        ("D99", "Denied - contact payer", "", "PY01", 100),   # FN, opaque
        ("PAID", "", "D02", "PY02", 100),        # FP
        ("PAID", "", "", "PY02", 100)]))         # TN
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == round(2 / 3, 4) and m["recall"] == round(2 / 3, 4)
    assert m["false_positive_rate"] == 0.5 and m["code_accuracy"] == 0.5
    assert m["recall_ceiling"] == round(2 / 3, 4) and m["opaque_d99_denials"] == 1
    assert m["by_payer"]["PY02"]["false_positive_rate"] == 0.5


def test_normalized_code_accuracy_counts_amendment_d99_as_d10_but_raw_does_not():
    m = compute_metrics(scored([("D99", "Contract amendment 3: whole hours", "D10", "PY03", 50),
                                ("D10", "Contract amendment 3: whole hours", "D10", "PY03", 50)]))
    assert m["code_accuracy"] == 1.0 and m["code_accuracy_raw"] == 0.5


def test_opaque_d99_caught_by_accident_is_excluded_from_normalized_code_accuracy():
    m = compute_metrics(scored([("D99", "Denied - contact payer", "D03", "PY01", 10),
                                ("D03", "late", "D03", "PY01", 10)]))
    assert m["code_accuracy"] == 1.0 and m["code_accuracy_raw"] == 0.5


def test_check_targets_passes_good_metrics_and_names_every_miss():
    good = {"precision": 0.96, "recall": 0.91, "false_positive_rate": 0.01, "code_accuracy": 0.95}
    assert check_targets(good) == []
    bad = {"precision": 0.90, "recall": 0.80, "false_positive_rate": 0.05, "code_accuracy": None}
    assert len(check_targets(bad)) == 4
    assert check_targets({**good, "false_positive_rate": 0.02}) == []     # the boundary passes
    assert check_targets({**good, "precision": 0.95}) == []
