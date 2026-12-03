"""Loader and split tests: every normalization has a pass and a fail case."""
import pandas as pd
import pytest

from src.evaluator import EVAL_FRACTION, check_split, make_split
from src.loader import (PAYER_ALIASES, aggregate_evv, load_auths, load_evv, load_history,
                        load_reference, load_to_check, parse_dates, parse_policy_doc)
from tests.conftest import CLAIM_COLS, HISTORY_COLS


def claim_row(claim_id="C1", payer="PY01", service="T1019", dos="2026-07-01", sub="2026-07-05",
              modifier="", status=None, code=""):
    base = f"{claim_id},AG001,{payer},PT0001,{service},{dos},{sub},10,AUTH1,{modifier},1,,61.0"
    if status is None:
        return base
    return base + f",{status},{61.0 if status == 'paid' else 0.0},{code},"


# --- payer / service / modifier normalization --------------------------------------------------

@pytest.mark.parametrize("raw,expected", sorted(PAYER_ALIASES.items()))
def test_all_nine_payer_spellings_map_to_an_id(csv_writer, raw, expected):
    path = csv_writer("c.csv", CLAIM_COLS, [claim_row(payer=raw)])
    assert load_to_check(path).loc[0, "payer_id"] == expected


def test_unmapped_payer_raises(csv_writer):
    path = csv_writer("c.csv", CLAIM_COLS, [claim_row(payer="Acme Health")])
    with pytest.raises(ValueError, match="unmapped payer"):
        load_to_check(path)


def test_service_code_and_modifier_are_cleaned(csv_writer):
    rows = [claim_row("C1", service="T1019 ", modifier=" U1"), claim_row("C2", modifier="u2"),
            claim_row("C3", modifier="U3 "), claim_row("C4", modifier="")]
    df = load_to_check(csv_writer("c.csv", CLAIM_COLS, rows))
    assert df["service_code"].tolist() == ["T1019"] * 4
    assert df["modifier"].tolist() == ["U1", "U2", "U3", ""]  # blank stays blank


# --- dates ---------------------------------------------------------------------------------

def test_mixed_date_formats_parse_month_first():
    s = pd.Series(["2026-09-13", "09/13/2026", "11/03/2026"])
    out = parse_dates(s, "d")
    assert out.tolist() == [pd.Timestamp("2026-09-13"), pd.Timestamp("2026-09-13"), pd.Timestamp("2026-11-03")]


@pytest.mark.parametrize("bad", ["2026-9-3", "13/45/2026", "not a date", ""])
def test_unparseable_date_raises(bad):
    with pytest.raises(ValueError):
        parse_dates(pd.Series(["2026-09-13", bad]), "d")


# --- history: dedupe and label consistency -----------------------------------------------------

def test_identical_duplicate_rows_collapse(csv_writer):
    row = claim_row("C1", status="paid")
    df, removed = load_history(csv_writer("h.csv", HISTORY_COLS, [row, row, claim_row("C2", status="paid")]))
    assert len(df) == 2 and removed == 1


def test_same_claim_id_with_different_content_raises(csv_writer):
    rows = [claim_row("C1", status="paid"), claim_row("C1", dos="2026-07-02", status="paid")]
    with pytest.raises(ValueError, match="different content"):
        load_history(csv_writer("h.csv", HISTORY_COLS, rows))


def test_outcome_is_paid_or_the_denial_code(csv_writer):
    rows = [claim_row("C1", status="paid"), claim_row("C2", status="denied", code="D03")]
    df, _ = load_history(csv_writer("h.csv", HISTORY_COLS, rows))
    assert df.set_index("claim_id")["outcome"].to_dict() == {"C1": "PAID", "C2": "D03"}


def test_paid_claim_with_a_denial_code_raises(csv_writer):
    with pytest.raises(ValueError, match="disagree"):
        load_history(csv_writer("h.csv", HISTORY_COLS, [claim_row("C1", status="paid", code="D03")]))


def test_duplicate_claim_ids_in_to_check_raise(csv_writer):
    with pytest.raises(ValueError, match="duplicate claim_id"):
        load_to_check(csv_writer("c.csv", CLAIM_COLS, [claim_row("C1"), claim_row("C1")]))


# --- EVV -------------------------------------------------------------------------------------

EVV_COLS = "visit_id,caregiver_id,patient_id,service_code,clock_in,clock_out,verification_status"


def visit(vid, start, end, status="verified", patient="PT0001", service="T1019"):
    return f"{vid},CG1,{patient},{service},{start},{end},{status}"


def test_overnight_visit_belongs_to_the_clock_in_date(csv_writer):
    v = load_evv(csv_writer("e.csv", EVV_COLS, [visit("V1", "2026-07-01 22:00", "2026-07-02 02:00")]))
    assert v.loc[0, "dos"] == pd.Timestamp("2026-07-01") and v.loc[0, "minutes"] == 240


def test_same_day_visits_are_summed_and_only_verified_time_counts(csv_writer):
    rows = [visit("V1", "2026-07-01 08:00", "2026-07-01 09:00"),            # 60 verified
            visit("V2", "2026-07-01 13:00", "2026-07-01 13:45"),            # 45 verified
            visit("V3", "2026-07-01 16:00", "2026-07-01 17:00", "rejected")]  # not evidence
    day = aggregate_evv(load_evv(csv_writer("e.csv", EVV_COLS, rows))).iloc[0]
    assert (day["n_visits"], day["minutes_all"], day["verified_minutes"]) == (3, 165, 105)
    assert bool(day["any_verified"]) and day["statuses"] == "rejected,verified"


def test_day_with_only_unverified_visits_has_no_verified_evidence(csv_writer):
    rows = [visit("V1", "2026-07-01 08:00", "2026-07-01 10:00", "manual_edit_pending")]
    day = aggregate_evv(load_evv(csv_writer("e.csv", EVV_COLS, rows))).iloc[0]
    assert not bool(day["any_verified"]) and day["verified_minutes"] == 0


def test_visits_for_different_services_stay_separate(csv_writer):
    rows = [visit("V1", "2026-07-01 08:00", "2026-07-01 09:00", service="T1019"),
            visit("V2", "2026-07-01 10:00", "2026-07-01 11:00", service="T1005")]
    assert len(aggregate_evv(load_evv(csv_writer("e.csv", EVV_COLS, rows)))) == 2


def test_non_positive_visit_duration_raises(csv_writer):
    with pytest.raises(ValueError, match="clock_out"):
        load_evv(csv_writer("e.csv", EVV_COLS, [visit("V1", "2026-07-01 10:00", "2026-07-01 10:00")]))


# --- authorizations --------------------------------------------------------------------------

AUTH_COLS = "auth_id,patient_id,payer_id,service_code,start_date,end_date,units_authorized"


def test_authorizations_load_with_dates_and_units(csv_writer):
    df = load_auths(csv_writer("a.csv", AUTH_COLS, ["AUTH1,PT0001,PY03,T1005,2026-06-01,2026-08-31,216"]))
    assert df.loc[0, "end_date"] == pd.Timestamp("2026-08-31") and df.loc[0, "units_authorized"] == 216


def test_authorization_with_unknown_payer_raises(csv_writer):
    with pytest.raises(ValueError, match="payer_id"):
        load_auths(csv_writer("a.csv", AUTH_COLS, ["AUTH1,PT0001,PY09,T1005,2026-06-01,2026-08-31,216"]))


# --- payer documents -------------------------------------------------------------------------

MANUAL = """# Northwind: Provider Manual (extract)

**Payer ID:** PY01

## 4.3 Units of service
Services are billed in 15-minute units.

## 6.1 Timely filing
Claims must be received within 30 calendar days.
"""

HANDBOOK = """# Summit Handbook

## Section 9: Claims for in-home services
9.1 Summit requires a verified EVV record.

9.3 Claims must be received within 60 calendar days of the date of service.
"""

UNNUMBERED = """# Harbor Guide

## Modifiers
Personal care (T1019) must be billed with modifier **U2**.
"""

BULLETIN = """# Northwind Health Plan: Provider Bulletin 2026-07

**Subject:** Extended timely filing
"""


def ids(doc):
    return [s.source_id for s in doc.sections]


def test_numbered_manual_sections_are_citable():
    doc = parse_policy_doc(MANUAL, "PY01", "manual", "PY01_x.md")
    assert ids(doc) == ["PY01 manual §4.3", "PY01 manual §6.1"]
    assert "30 calendar days" in doc.sections[1].text


def test_numbered_paragraphs_inside_a_section_are_individually_citable():
    doc = parse_policy_doc(HANDBOOK, "PY03", "manual", "PY03_x.md")
    assert ids(doc) == ["PY03 manual §9", "PY03 manual §9.1", "PY03 manual §9.3"]
    assert doc.sections[2].text.startswith("9.3 Claims must be received within 60")


def test_unnumbered_heading_falls_back_to_its_title():
    assert ids(parse_policy_doc(UNNUMBERED, "PY02", "manual", "PY02_x.md")) == ["PY02 manual: Modifiers"]


def test_bulletin_is_one_section_named_by_issue():
    doc = parse_policy_doc(BULLETIN, "PY01", "bulletin", "PY01_northwind_bulletin_2026-07.md")
    assert ids(doc) == ["PY01 bulletin 2026-07"] and "Extended timely filing" in doc.sections[0].text


def test_reference_articles_load_verbatim_without_surrounding_whitespace(tmp_path):
    (tmp_path / "billing_basics.md").write_text("# Basics\n\nA visit belongs to the clock-in date.\n")
    (tmp_path / "denial_codes.md").write_text("| D01 | No verified EVV |\n")
    assert load_reference(tmp_path) == {"billing_basics": "# Basics\n\nA visit belongs to the clock-in date.",
                                        "denial_codes": "| D01 | No verified EVV |"}


# --- dev/eval split --------------------------------------------------------------------------

def test_split_is_deterministic_for_a_seed_and_differs_for_another(history_frame):
    a, b = make_split(history_frame), make_split(history_frame)
    assert a.equals(b)
    assert not a["split"].equals(make_split(history_frame, seed=7)["split"])


def test_split_is_stratified_by_payer_and_outcome(history_frame):
    split = make_split(history_frame)
    n_eval = split[split["split"] == "eval"].groupby(["payer_id", "outcome"]).size().to_dict()
    assert n_eval[("PY01", "PAID")] == 18 and n_eval[("PY01", "D03")] == 3  # 30% of 60 and 10
    assert ("PY02", "D04") not in n_eval  # a single-claim stratum rounds to 0 eval claims
    assert check_split(split, history_frame) == []


def test_split_is_complete_and_disjoint(history_frame):
    split = make_split(history_frame)
    assert sorted(split["claim_id"]) == sorted(history_frame["claim_id"])
    assert set(split["split"]) == {"dev", "eval"}


def test_check_split_flags_a_skewed_stratum(history_frame):
    split = make_split(history_frame)
    split.loc[split["payer_id"] == "PY01", "split"] = "dev"  # nothing from PY01 in eval
    assert any("PY01|PAID" in p for p in check_split(split, history_frame))


def test_check_split_flags_missing_and_duplicate_claims(history_frame):
    split = make_split(history_frame)
    assert any("cover" in p for p in check_split(split.iloc[1:], history_frame))
    assert any("more than once" in p for p in check_split(pd.concat([split, split.iloc[:1]]), history_frame))


def test_eval_fraction_default_is_thirty_percent():
    assert EVAL_FRACTION == 0.30
