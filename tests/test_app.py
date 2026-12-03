"""Human-in-the-loop tests: the review-log layer, the Streamlit app driven headlessly with AppTest,
and the predictions deliverable. The app tests use a synthetic queue; one extra test uses the real data."""
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import pipeline
from src.llm_triage import Triager
from src.rules import State, evaluate_claim
from tests.test_llm_triage import (CLEAN_CLAIM, CLEAN_VERDICT, CTX, D09_CLAIM, D09_VERDICT, DOCS, REFERENCE,
                                   FakeClient, good, triager)

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


def full_claim(c):
    """The claim fields the queue and the app display."""
    return {**c, "agency_id": "AG001"}


# --- review log and priority ---------------------------------------------------------------------------------

def rec(risk="HIGH", billed=100.0, status="denied", flags=(), triage=None):
    return {"claim": {"billed_amount": billed},
            "verdict": {"predicted_status": status, "review_flags": list(flags)}, "triage": triage}


def test_priority_is_risk_weight_times_dollars():
    assert pipeline.priority_score(rec(billed=100)) == 300                       # denied -> HIGH x 100
    assert pipeline.priority_score(rec(status="paid", flags=["pending_evv"], billed=100)) == 200   # MEDIUM
    assert pipeline.priority_score(rec(status="paid", billed=100)) == 100                           # LOW
    assert pipeline.priority_score(rec(billed=500)) > pipeline.priority_score(rec(billed=100))


def test_record_risk_prefers_the_ai_risk_when_the_claim_was_triaged():
    triage = {"triage": {"risk_level": "MEDIUM"}}
    assert pipeline.record_risk(rec(triage=triage)) == "MEDIUM"
    assert pipeline.record_risk(rec(status="paid", flags=[])) == "LOW"


def test_a_decision_is_appended_to_the_log_with_all_fields(tmp_path):
    row = pipeline.append_decision(tmp_path, "C1", "approve", reviewer="AB", predicted_code="D09", triage_source="llm")
    log = pd.read_csv(tmp_path / "review_log.csv", dtype=str, keep_default_na=False)
    assert list(log.columns) == pipeline.REVIEW_LOG_COLUMNS and len(log) == 1
    assert log.loc[0, "claim_id"] == "C1" and log.loc[0, "decision"] == "approve" and row["reviewer"] == "AB"


def test_the_log_is_append_only_and_the_latest_decision_wins(tmp_path):
    pipeline.append_decision(tmp_path, "C1", "hold")
    pipeline.append_decision(tmp_path, "C2", "approve")
    pipeline.append_decision(tmp_path, "C1", "override", reason="payer confirmed by phone")
    assert len(pd.read_csv(tmp_path / "review_log.csv")) == 3
    latest = pipeline.latest_decisions(tmp_path)
    assert latest["C1"]["decision"] == "override" and latest["C2"]["decision"] == "approve"


def test_an_override_needs_a_reason_and_a_decision_must_be_valid(tmp_path):
    with pytest.raises(ValueError, match="reason"):
        pipeline.append_decision(tmp_path, "C1", "override", reason="   ")
    with pytest.raises(ValueError, match="decision"):
        pipeline.append_decision(tmp_path, "C1", "submit")
    assert not (tmp_path / "review_log.csv").exists()                          # nothing was written


def test_latest_decisions_is_empty_before_anything_is_logged(tmp_path):
    assert pipeline.latest_decisions(tmp_path) == {}


def no_client():
    raise AssertionError("a cache read must never create an API client")


def test_a_rules_rebuild_keeps_cached_ai_triage_with_no_api_call(tmp_path):
    triager(tmp_path, FakeClient(good())).triage(D09_CLAIM, D09_VERDICT)           # paid for in an earlier run
    offline = Triager(DOCS, REFERENCE, CTX, cache_dir=tmp_path / "cache", client_factory=no_client)
    outcomes = {}
    added = pipeline.attach_cached([(D09_CLAIM, D09_VERDICT), (CLEAN_CLAIM, CLEAN_VERDICT)], outcomes, offline)
    assert added == 1 and list(outcomes) == ["C1"]                                    # the clean claim is never triaged
    assert outcomes["C1"].source == "cache" and outcomes["C1"].cost_usd == 0


def test_attach_cached_never_overwrites_a_result_from_this_run_or_adds_uncached_claims(tmp_path):
    t = triager(tmp_path, FakeClient(good()))
    t.triage(D09_CLAIM, D09_VERDICT)
    offline = Triager(DOCS, REFERENCE, CTX, cache_dir=tmp_path / "cache", client_factory=no_client)
    fresh = {"C1": "this run's result"}
    assert pipeline.attach_cached([(D09_CLAIM, D09_VERDICT)], fresh, offline) == 0 and fresh["C1"] == "this run's result"
    other = {**D09_CLAIM, "claim_id": "C9"}                                            # flagged but never triaged
    assert pipeline.attach_cached([(other, D09_VERDICT.model_copy(update={"claim_id": "C9"}))], {}, offline) == 0


# --- the Streamlit app, driven headlessly -------------------------------------------------------------------------

@pytest.fixture
def queue_dir(tmp_path, monkeypatch):
    """A tiny queue: one rules-predicted denial with an AI triage, one clean claim, one corrected claim."""
    corrected = full_claim({**CLEAN_CLAIM, "claim_id": "C3", "frequency_code": "7", "original_claim_id": "C0"})
    items = [(full_claim(D09_CLAIM), D09_VERDICT), (full_claim(CLEAN_CLAIM), CLEAN_VERDICT),
             (corrected, evaluate_claim(corrected, CTX, State.empty()))]
    outcome = triager(tmp_path, FakeClient(good())).triage(D09_CLAIM, D09_VERDICT)
    out = tmp_path / "out"
    pipeline.write_outputs(items, {"C1": outcome}, out, CTX)
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", out)
    return out


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def test_the_app_renders_the_queue_without_errors(queue_dir):
    at = run_app()
    assert not at.exception
    assert [m.label for m in at.metric] == ["Unsubmitted claims", "Predicted denials", "$ at risk", "Need a person", "Decided so far"]
    assert at.metric[0].value == "3" and at.metric[1].value == "1"
    assert "advisory only" in at.caption[0].value.lower()


def test_the_default_view_lists_what_needs_a_person_and_the_riskiest_first(queue_dir):
    at = run_app()
    assert at.selectbox(key="claim_pick").options[0].startswith("C1 ·")           # the HIGH-risk denial leads the queue
    assert len(at.selectbox(key="claim_pick").options) == 2                       # the clean claim C2 is not in "Needs review"
    at.radio(key="view").set_value("All claims").run()
    assert len(at.selectbox(key="claim_pick").options) == 3


def test_the_detail_shows_the_rules_evidence_policy_and_the_ai_second_reading(queue_dir):
    at = run_app()
    text = " ".join([e.value for e in at.markdown] + [e.value for e in at.error] + [e.value for e in at.caption])
    assert "denial: D09" in text                                                  # the rules verdict
    assert "127 verified minutes" in text                                         # the evidence behind it
    assert "PY01 manual §4.3" in text                                             # the citation
    assert "Reduce units from 9 to 8" in text                                     # the AI's suggested fix


def test_claim_facts_give_the_evidence_on_file_and_the_units_it_supports():
    facts = pipeline.claim_facts(D09_CLAIM, D09_VERDICT, CTX)
    assert facts["evv"]["verified_minutes"] == 127 and facts["evv"]["units_supported"] == 8     # Northwind 8-minute rule
    assert facts["evv"]["rounding"] == "8-minute rule" and facts["authorization"]["auth_id"] == "AUTH1"
    no_visit = {**D09_CLAIM, "date_of_service": pd.Timestamp("2026-07-02")}
    assert pipeline.claim_facts(no_visit, D09_VERDICT, CTX)["evv"] is None


def test_the_detail_shows_the_evidence_on_file_next_to_the_claim(queue_dir):
    text = " ".join(e.value for e in run_app().markdown)
    assert "Evidence on file" in text and "127 minutes" in text and "8 (8-minute rule)" in text
    assert "AUTH1" in text and "Units authorized" in text


def test_the_queue_table_names_the_code_and_the_extra_reasons_to_look(queue_dir):
    at = run_app()
    at.radio(key="view").set_value("All claims").run()
    df = at.dataframe[0].value.set_index("claim_id")
    assert df.loc["C1", "prediction"] == "D09 · Units exceed EVV time" and df.loc["C2", "prediction"] == "Paid"
    assert df.loc["C3", "also"] == "Corrected claim" and df.loc["C1", "also"] == ""          # the denial itself is not repeated


def test_the_batch_overview_charts_money_at_risk_and_why_claims_need_a_person(queue_dir):
    at = run_app()
    assert len(at.get("vega_lite_chart")) == 2 and not at.exception
    assert any("$ at risk by predicted denial reason" in m.value for m in at.markdown)


def test_an_ai_reading_that_disagrees_with_the_rules_is_badged(tmp_path, monkeypatch):
    other = triager(tmp_path, FakeClient(good(predicted_denial_code="D07"))).triage(D09_CLAIM, D09_VERDICT)
    out = tmp_path / "out"
    pipeline.write_outputs([(full_claim(D09_CLAIM), D09_VERDICT)], {"C1": other}, out, CTX)
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", out)
    text = " ".join(e.value for e in run_app().markdown)
    assert "Reads it as D07, not D09" in text


def test_approve_writes_a_log_row_and_the_queue_shows_the_decision(queue_dir):
    at = run_app()
    at.text_input(key="reviewer").input("QA").run()
    at.button(key="approve").click().run()
    log = pd.read_csv(queue_dir / "review_log.csv", dtype=str, keep_default_na=False)
    assert len(log) == 1 and log.loc[0, "claim_id"] == "C1" and log.loc[0, "decision"] == "approve"
    assert log.loc[0, "reviewer"] == "QA" and log.loc[0, "predicted_code"] == "D09" and log.loc[0, "triage_source"] == "llm"
    assert not at.exception and at.metric[4].value == "1"


def test_override_without_a_reason_is_refused_and_with_a_reason_is_logged(queue_dir):
    at = run_app()
    at.button(key="override").click().run()
    assert any("reason" in e.value.lower() for e in at.error)
    assert not (queue_dir / "review_log.csv").exists()
    at.text_area(key="reason_C1").input("Payer confirmed 9 units by phone").run()
    at.button(key="override").click().run()
    log = pd.read_csv(queue_dir / "review_log.csv", dtype=str, keep_default_na=False)
    assert log.loc[0, "decision"] == "override" and log.loc[0, "reason"] == "Payer confirmed 9 units by phone"


def test_a_reason_typed_for_one_claim_never_carries_over_to_the_next(queue_dir):
    at = run_app()
    assert len(at.text_area) == 1                                                  # the one reason box, found by position
    at.text_area[0].input("Payer confirmed 9 units by phone").run()
    at.selectbox(key="claim_pick").select_index(1).run()                          # open the next claim, C3
    assert at.selectbox(key="claim_pick").value == "C3" and at.text_area[0].value == ""
    at.button(key="override").click().run()
    assert any("reason" in e.value.lower() for e in at.error)                      # refused: C3 has no reason of its own
    assert not (queue_dir / "review_log.csv").exists()


def test_hold_is_logged_and_never_changes_the_claim_or_the_verdict(queue_dir):
    before = (queue_dir / "review_queue.json").read_text()
    at = run_app()
    at.button(key="hold").click().run()
    assert pd.read_csv(queue_dir / "review_log.csv").loc[0, "decision"] == "hold"
    assert (queue_dir / "review_queue.json").read_text() == before                # the app never edits claims


def test_filters_narrow_the_queue(queue_dir):
    at = run_app()
    at.radio(key="view").set_value("All claims").run()
    at.multiselect(key="codes").set_value(["D09"]).run()
    assert len(at.selectbox(key="claim_pick").options) == 1
    at.checkbox(key="undecided").check().run()
    assert not at.exception


def test_a_corrected_claim_is_flagged_for_a_person(queue_dir):
    at = run_app()
    at.selectbox(key="claim_pick").select_index(1).run()
    assert any("Corrected claim" in w.value for w in at.warning)


def test_an_untested_precedence_flag_and_an_ai_failure_reason_are_shown(tmp_path, monkeypatch):
    flagged = D09_VERDICT.model_copy(update={"review_flags": ["untested_precedence"]})
    failed = triager(tmp_path, FakeClient(text="{not json", stop_reason="max_tokens")).triage(D09_CLAIM, flagged)
    out = tmp_path / "out"
    pipeline.write_outputs([(full_claim(D09_CLAIM), flagged)], {"C1": failed}, out)
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", out)
    at = run_app()
    assert not at.exception
    assert any("no past claim shows which one this payer reports first" in w.value for w in at.warning)
    assert any("truncated" in i.value and "rules engine's own explanation" in i.value for i in at.info)


def test_the_evaluation_tab_says_so_when_there_is_no_backtest_yet(queue_dir):
    info = [i.value for i in run_app().info]
    assert any("No backtest yet" in v for v in info) and any("No AI evaluation yet" in v for v in info)


def test_the_evaluation_tab_shows_the_ai_evaluation_and_who_was_right(queue_dir):
    from src.evaluator import score_triage
    from tests.test_evaluator import rec
    m = score_triage([rec(), rec(cid="C2", rules="D10", model="D09", actual="D10", confidence=0.6)])
    (queue_dir / "llm_metrics_dev.json").write_text(json.dumps(m))
    at = run_app()
    assert not at.exception and not any("No AI evaluation yet" in i.value for i in at.info)
    text = " ".join(e.value for e in at.markdown)
    assert "The payer agreed with the rules on 1 of them and with the AI on 0" in text


def test_the_evaluation_tab_shows_dev_and_eval_metrics_when_present(queue_dir):
    prod = {"claims": 100, "denied": 30, "precision": 0.99, "recall": 0.94, "recall_ceiling": 0.94,
            "false_positive_rate": 0.0, "code_accuracy": 1.0, "code_accuracy_raw": 0.98, "fn": 2, "fp": 0,
            "by_payer": {"PY01": {"claims": 100, "precision": 1.0}}, "by_code": {"D09": {"actual": 5, "exact": 5}}}
    for name in ("dev", "eval"):
        (queue_dir / f"metrics_{name}.json").write_text(json.dumps({"production": prod}))
    at = run_app()
    assert not at.exception and not any("No backtest yet" in i.value for i in at.info)
    assert len(at.dataframe) >= 3                                                  # headline, by payer, by code


# --- the real data -------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not (ROOT / "data" / "claims_to_check.csv").exists(), reason="data/ is not available")
def test_the_app_renders_the_real_queue_built_by_the_rules(tmp_path, monkeypatch):
    out = tmp_path / "real"
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", out)
    at = run_app()                                                                   # no queue yet: the app builds it, $0
    assert not at.exception and (out / "review_queue.json").exists()
    assert at.metric[0].value == "546" and at.metric[1].value == "169"
    assert len(at.selectbox(key="claim_pick").options) > 100


# --- the predictions deliverable ---------------------------------------------------------------------------------------

@pytest.mark.skipif(not (ROOT / "predictions.csv").exists(), reason="predictions.csv has not been generated")
def test_predictions_csv_is_valid():
    df = pd.read_csv(ROOT / "predictions.csv", dtype=str, keep_default_na=False)
    assert list(df.columns) == ["claim_id", "status", "denial_code"]
    assert len(df) == 546 and df["claim_id"].is_unique
    assert set(df["status"]) <= {"paid", "denied"}
    assert ((df["status"] == "denied") == (df["denial_code"] != "")).all()
    assert set(df.loc[df["status"] == "denied", "denial_code"]) <= {f"D{n:02d}" for n in range(1, 11)}
    if (ROOT / "data" / "claims_to_check.csv").exists():
        ids = set(pd.read_csv(ROOT / "data" / "claims_to_check.csv", dtype=str)["claim_id"])
        assert set(df["claim_id"]) == ids
