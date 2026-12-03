"""LLM triage tests. A fake client stands in for the API: no network, no key, $0."""
import json
from types import SimpleNamespace

import anthropic
import httpx2
import pandas as pd
import pytest
from pydantic import ValidationError

from src import llm_triage, pipeline
from src.llm_triage import (CONFIDENCE_FLOOR, MODEL, BudgetError, MissingApiKey, TriageResult, Triager,
                            apply_guards, build_payload, build_system_prompt, cache_key, check_budget,
                            cost_usd, fallback_result, select_for_triage)
from src.loader import DATA_DIR, parse_policy_doc
from src.rules import Context, RuleHit, RuleVerdict, State, evaluate_claim
from tests.test_rules import D, auth_row, evv_row
from tests.test_rules import claim as _rule_test_claim


def claim(**kw):
    """The rule tests' claim plus the fields every real claim carries."""
    return {**_rule_test_claim(**kw), "billed_amount": 48.8, "original_claim_id": ""}


PY01 ="""# Northwind Manual

## 4.2 Electronic Visit Verification
Claims without a verified EVV record will be denied.

## 4.3 Units of service
Northwind follows the 8-minute rule.

## 6.1 Timely filing
Claims must be received within 30 calendar days.
"""
BULLETIN = "# Northwind Health Plan: Provider Bulletin 2026-07\n\nFor dates of service on or after 1 August 2026 the limit is 45 days.\n"
PY02 = "# Harbor Guide\n\n## Modifiers\nT1019 must be billed with modifier U2.\n"
PY03 = "# Summit Handbook\n\n## Section 9: Claims\n9.1 Verified EVV.\n\n9.5 Additional requirements may apply.\n"
DOCS = [parse_policy_doc(PY01, "PY01", "manual", "PY01_manual.md"),
        parse_policy_doc(BULLETIN, "PY01", "bulletin", "PY01_bulletin_2026-07.md"),
        parse_policy_doc(PY02, "PY02", "manual", "PY02_manual.md"),
        parse_policy_doc(PY03, "PY03", "manual", "PY03_manual.md")]
REFERENCE = {"billing_basics": "BASICS TEXT", "denial_codes": "| D09 | Billed units exceed the EVV-verified time |"}
WHITELIST = {"PY01 manual §4.2", "PY01 manual §4.3", "PY01 manual §6.1", "PY01 bulletin 2026-07",
             "PY02 manual: Modifiers", "PY03 manual §9", "PY03 manual §9.1", "PY03 manual §9.5"}


def make_ctx(c):
    key = (c["patient_id"], c["service_code"], c["date_of_service"].date())
    return Context(evv={key: evv_row(127)}, auths={"AUTH1": auth_row()})


D09_CLAIM = claim(units=9)                         # Northwind: 127 verified minutes support only 8 units
CTX = make_ctx(D09_CLAIM)
D09_VERDICT = evaluate_claim(D09_CLAIM, CTX, State.empty())
CLEAN_CLAIM = claim(claim_id="C2", units=8)
CLEAN_VERDICT = evaluate_claim(CLEAN_CLAIM, CTX, State.empty())


def good(**kw):
    base = dict(risk_level="HIGH", predicted_denial_code="D09",
                predicted_denial_reason="9 units billed but 127 verified minutes support only 8.",
                cited_policy_source="PY01 manual §4.3", suggested_fix="Reduce units from 9 to 8.",
                confidence=0.9, requires_human_review=False)
    return TriageResult(**{**base, **kw})


class FakeClient:
    """Stands in for anthropic.Anthropic(): records calls and returns a canned message whose text block holds
    `result` as JSON (or `text` verbatim, to simulate a broken output)."""
    def __init__(self, result=None, error=None, usage=(2000, 300, 0, 0), text=None, stop_reason="end_turn"):
        self.calls, self.result, self.error, self.usage = [], result, error, usage
        self.text, self.stop_reason = text, stop_reason
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        i, o, r, w = self.usage
        body = self.text if self.text is not None else (self.result.model_dump_json() if self.result else "")
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=body)] if body else [],
                               stop_reason=self.stop_reason,
                               usage=SimpleNamespace(input_tokens=i, output_tokens=o,
                                                     cache_read_input_tokens=r, cache_creation_input_tokens=w))


def triager(tmp_path, client):
    return Triager(DOCS, REFERENCE, CTX, cache_dir=tmp_path / "cache", client_factory=lambda: client)


# --- schema ----------------------------------------------------------------------------------------

def test_a_valid_result_parses():
    r = good()
    assert r.risk_level == "HIGH" and r.confidence == 0.9 and r.requires_human_review is False


@pytest.mark.parametrize("field,value", [
    ("risk_level", "SEVERE"), ("predicted_denial_code", "D11"), ("confidence", 1.01), ("confidence", -0.1),
    ("confidence", "high"), ("requires_human_review", "maybe"), ("suggested_fix", ""), ("cited_policy_source", ""),
    ("predicted_denial_reason", "")])
def test_schema_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        good(**{field: value})


def test_schema_rejects_missing_and_extra_fields():
    data = good().model_dump()
    del data["suggested_fix"]
    with pytest.raises(ValidationError):
        TriageResult(**data)
    with pytest.raises(ValidationError):
        TriageResult(**{**good().model_dump(), "notes": "extra"})


@pytest.mark.parametrize("confidence", [0.0, 0.75, 1.0])
def test_schema_accepts_confidence_boundaries(confidence):
    assert good(confidence=confidence).confidence == confidence


def test_the_required_fields_from_the_spec_are_all_present():
    required = {"risk_level", "predicted_denial_reason", "cited_policy_source", "suggested_fix",
                "confidence", "requires_human_review"}
    assert required <= set(TriageResult.model_fields)


# --- guards --------------------------------------------------------------------------------------------

def guarded(result, claim_=D09_CLAIM, verdict=D09_VERDICT):
    return apply_guards(result, claim_, verdict, WHITELIST)


def test_a_confident_agreeing_cited_result_needs_no_review():
    final, reasons = guarded(good())
    assert reasons == [] and final.requires_human_review is False


def test_confidence_below_the_floor_forces_review_and_the_floor_itself_passes():
    assert guarded(good(confidence=0.74))[1] == ["low_confidence"]
    assert guarded(good(confidence=CONFIDENCE_FLOOR))[1] == []
    assert guarded(good(confidence=0.74))[0].requires_human_review is True


@pytest.mark.parametrize("cited", ["PY01 manual §9.9", "made up", "PY02 manual: Modifiers"])
def test_an_unknown_or_other_payer_citation_forces_review(cited):
    final, reasons = guarded(good(cited_policy_source=cited))
    assert "invalid_citation" in reasons and final.requires_human_review


def test_a_bulletin_citation_is_valid():
    assert guarded(good(cited_policy_source="PY01 bulletin 2026-07"))[1] == []


def test_the_models_code_disagreeing_with_the_rules_forces_review():
    final, reasons = guarded(good(predicted_denial_code="D01"))
    assert reasons == ["code_disagrees_with_rules"] and final.requires_human_review


def test_the_rules_saying_paid_and_the_model_saying_none_agree():
    flagged = evaluate_claim(claim(claim_id="C3", frequency_code="7"), CTX, State.empty())
    r = good(risk_level="MEDIUM", predicted_denial_code="NONE", cited_policy_source="PY01 manual §4.2")
    assert guarded(r, claim(claim_id="C3", frequency_code="7"), flagged)[1] == ["rule_flag:corrected_claim"]


def test_the_models_own_review_request_is_honoured():
    assert guarded(good(requires_human_review=True))[1] == ["model_requested_review"]


@pytest.mark.parametrize("flag", ["inferred_rule", "corrected_claim", "pending_evv"])
def test_rule_flags_force_review_even_when_the_model_is_confident(flag):
    verdict = D09_VERDICT.model_copy(update={"review_flags": [flag]})
    final, reasons = guarded(good(), verdict=verdict)
    assert reasons == [f"rule_flag:{flag}"] and final.requires_human_review


def test_risk_never_ranks_below_what_the_rules_say():
    assert guarded(good(risk_level="LOW"))[0].risk_level == "HIGH"          # rules predict a denial
    assert guarded(good(risk_level="HIGH", predicted_denial_code="NONE"), CLEAN_CLAIM, CLEAN_VERDICT)[0].risk_level == "HIGH"


def test_guards_never_change_the_rules_verdict():
    before = D09_VERDICT.model_dump()
    guarded(good(predicted_denial_code="D01", confidence=0.1))
    assert D09_VERDICT.model_dump() == before and D09_VERDICT.predicted_code == "D09"


def test_no_result_falls_back_to_the_rules_findings_flagged_for_review():
    final, reasons = guarded(None)
    assert reasons[0] == "llm_unavailable" and final.requires_human_review and final.confidence == 0.0
    assert final.predicted_denial_code == "D09" and final.cited_policy_source == "PY01 manual §4.3"
    assert "127 verified minutes" in final.predicted_denial_reason
    assert TriageResult.model_validate(final.model_dump())                    # the fallback is schema-valid


def test_fallback_for_a_flagged_but_payable_claim_is_valid_too():
    c = claim(claim_id="C3", frequency_code="7")
    r = fallback_result(c, evaluate_claim(c, CTX, State.empty()))
    assert r.predicted_denial_code == "NONE" and r.risk_level == "MEDIUM" and r.requires_human_review


# --- prompt, payload, cache key ----------------------------------------------------------------------------

def test_system_prompt_is_deterministic_and_contains_every_document_and_citable_source():
    p = build_system_prompt(DOCS, REFERENCE)
    assert p == build_system_prompt(list(reversed(DOCS)), REFERENCE)         # order of loading must not matter
    for text in (PY01.strip(), BULLETIN.strip(), PY02.strip(), "BASICS TEXT", REFERENCE["denial_codes"]):
        assert text in p
    for source in WHITELIST:
        assert f"- {source}" in p
    assert "AUTHORITATIVE" in p and "never change" in p


def test_payload_carries_the_facts_the_rules_used():
    pl = build_payload(D09_CLAIM, CTX and D09_VERDICT, CTX)
    assert pl["claim"]["date_of_service"] == "2026-07-01 (Wednesday)" and pl["claim"]["units"] == 9
    assert pl["evv"]["verified_minutes"] == 127 and pl["authorization"]["units_authorized"] == 216
    assert pl["rules_verdict"]["predicted_code"] == "D09"
    assert pl["rules_verdict"]["hits"][0]["policy_ref"] == "PY01 manual §4.3"
    json.dumps(pl)                                                            # JSON-serializable as is


def test_payload_handles_a_claim_with_no_evv_and_no_auth():
    c = claim(auth_id="")
    pl = build_payload(c, evaluate_claim(c, Context(evv={}, auths={}), State.empty()), Context(evv={}, auths={}))
    assert pl["evv"] is None and pl["authorization"] is None and pl["claim"]["auth_id"] is None


def test_cache_key_is_stable_and_changes_with_claim_prompt_and_payload():
    system, pl = build_system_prompt(DOCS, REFERENCE), build_payload(D09_CLAIM, D09_VERDICT, CTX)
    k = cache_key("C1", system, pl)
    assert k == cache_key("C1", system, pl) and k.startswith("C1_")
    assert k != cache_key("C9", system, pl)
    assert k != cache_key("C1", system + " tweak", pl)
    assert k != cache_key("C1", system, {**pl, "claim": {**pl["claim"], "units": 8}})


# --- the Triager: call parameters, caching, failure paths ------------------------------------------------------

def test_the_call_uses_haiku_a_cached_system_prefix_and_strict_structured_output(tmp_path):
    client = FakeClient(good())
    triager(tmp_path, client).triage(D09_CLAIM, D09_VERDICT)
    call = client.calls[0]
    assert call["model"] == MODEL == "claude-haiku-5-5"
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    schema = anthropic.transform_schema(TriageResult.model_json_schema())          # what messages.parse would send
    assert call["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": schema}}
    assert schema["additionalProperties"] is False and set(schema["required"]) == set(TriageResult.model_fields)
    assert call["max_tokens"] >= 4000                                         # Haiku 5.5's thinking counts toward it
    assert not {"temperature", "top_p", "top_k"} & set(call)                   # sampling params are rejected by Haiku 5.5
    assert "127" in call["messages"][0]["content"]


def test_a_live_call_returns_the_guarded_result_with_usage_and_cost(tmp_path):
    client = FakeClient(good(), usage=(500, 300, 2000, 0))
    o = triager(tmp_path, client).triage(D09_CLAIM, D09_VERDICT)
    assert o.source == "llm" and o.triage.requires_human_review is False and o.review_reasons == []
    assert (o.input_tokens, o.output_tokens, o.cache_read_tokens) == (500, 300, 2000)
    assert o.cost_usd == cost_usd(500, 300, 2000, 0) > 0


def test_the_second_run_is_served_from_the_cache_with_zero_calls_and_zero_cost(tmp_path):
    client = FakeClient(good())
    t = triager(tmp_path, client)
    first, second = t.triage(D09_CLAIM, D09_VERDICT), t.triage(D09_CLAIM, D09_VERDICT)
    assert len(client.calls) == 1
    assert second.source == "cache" and second.cost_usd == 0 and second.input_tokens == 0
    assert second.triage == first.triage
    assert len(list((tmp_path / "cache").glob("C1_*.json"))) == 1


def test_cached_results_work_offline_with_no_client_or_key(tmp_path):
    triager(tmp_path, FakeClient(good())).triage(D09_CLAIM, D09_VERDICT)
    offline = Triager(DOCS, REFERENCE, CTX, cache_dir=tmp_path / "cache",
                      client_factory=lambda: (_ for _ in ()).throw(AssertionError("must not create a client")))
    assert offline.triage(D09_CLAIM, D09_VERDICT).source == "cache"


def test_the_guards_are_reapplied_to_cached_results(tmp_path):
    t = triager(tmp_path, FakeClient(good(confidence=0.5)))
    assert t.triage(D09_CLAIM, D09_VERDICT).review_reasons == ["low_confidence"]
    assert t.triage(D09_CLAIM, D09_VERDICT).review_reasons == ["low_confidence"]    # same from the cache


def test_a_changed_rules_verdict_misses_the_cache(tmp_path):
    client = FakeClient(good())
    t = triager(tmp_path, client)
    t.triage(D09_CLAIM, D09_VERDICT)
    t.triage(D09_CLAIM, D09_VERDICT.model_copy(update={"review_flags": ["pending_evv"]}))
    assert len(client.calls) == 2


@pytest.mark.parametrize("error", [
    ValueError("could not parse the model output"),
    ValidationError.from_exception_data("TriageResult", [{"type": "missing", "loc": ("confidence",), "input": {}}]),
    anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))])
def test_a_failed_call_or_parse_falls_back_to_review_and_is_not_cached(tmp_path, error):
    client = FakeClient(error=error)
    t = triager(tmp_path, client)
    o = t.triage(D09_CLAIM, D09_VERDICT)
    assert o.source == "fallback" and "llm_unavailable" in o.review_reasons and o.triage.requires_human_review
    assert o.cost_usd == 0 and not list((tmp_path / "cache").glob("*.json"))
    t.triage(D09_CLAIM, D09_VERDICT)
    assert len(client.calls) == 2                                              # retried next time, not poisoned


def test_a_refusal_or_truncated_response_with_no_parsed_output_falls_back(tmp_path):
    o = triager(tmp_path, FakeClient(result=None)).triage(D09_CLAIM, D09_VERDICT)
    assert o.source == "fallback" and o.triage.requires_human_review and o.triage.confidence == 0.0


@pytest.mark.parametrize("error,why", [
    (ValueError("bad request"), "client_error"),
    (anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com")),
     "api_error: APIConnectionError"),
    (anthropic.InternalServerError(message="overloaded", body=None, response=httpx2.Response(
        529, request=httpx2.Request("POST", "https://api.anthropic.com"))), "api_error: HTTP 529")])
def test_a_fallback_records_why_the_call_failed(tmp_path, error, why):
    o = triager(tmp_path, FakeClient(error=error)).triage(D09_CLAIM, D09_VERDICT)
    assert o.source == "fallback" and o.error.startswith(why)
    assert "C1" not in o.error and "PY01" not in o.error                         # the failure type only, no claim data


def test_a_response_without_a_result_records_the_stop_reason_and_keeps_the_billed_usage(tmp_path):
    o = triager(tmp_path, FakeClient(result=None, stop_reason="refusal")).triage(D09_CLAIM, D09_VERDICT)
    assert o.error == "no_output: stop_reason=refusal"
    assert o.input_tokens == 2000 and o.cost_usd > 0                             # tokens were spent, so they are counted


def test_output_cut_off_at_max_tokens_is_reported_as_truncated_and_still_costed(tmp_path):
    client = FakeClient(text='{"risk_level": "HIGH", "predicted_denial_code": "D0', stop_reason="max_tokens",
                        usage=(500, 4000, 2000, 0))
    t = triager(tmp_path, client)
    o = t.triage(D09_CLAIM, D09_VERDICT)
    assert o.source == "fallback" and o.error.startswith("truncated") and o.triage.requires_human_review
    assert o.output_tokens == 4000 and o.cost_usd == cost_usd(500, 4000, 2000, 0)
    assert not list((tmp_path / "cache").glob("*.json"))                         # never cached: retried next run


@pytest.mark.parametrize("change,why", [
    ({"confidence": 85}, "confidence (less_than_equal)"),                        # 85 instead of 0.85
    ({"suggested_fix": ""}, "suggested_fix (string_too_short)"),
    ({"extra": "x"}, "extra (extra_forbidden)")])
def test_json_that_breaks_the_pydantic_schema_is_rejected_and_names_the_field(tmp_path, change, why):
    text = json.dumps({**good().model_dump(), **change})
    o = triager(tmp_path, FakeClient(text=text)).triage(D09_CLAIM, D09_VERDICT)
    assert o.source == "fallback" and o.error == f"schema_violation: {why}"
    assert o.triage.confidence == 0.0 and "llm_unavailable" in o.review_reasons     # the rules' own explanation instead


def test_a_successful_or_cached_result_has_no_error(tmp_path):
    t = triager(tmp_path, FakeClient(good()))
    assert t.triage(D09_CLAIM, D09_VERDICT).error == "" and t.triage(D09_CLAIM, D09_VERDICT).error == ""


def test_a_corrupt_cache_file_is_ignored_and_refreshed(tmp_path):
    client = FakeClient(good())
    t = triager(tmp_path, client)
    path, _ = t.prepare(D09_CLAIM, D09_VERDICT)
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    assert t.triage(D09_CLAIM, D09_VERDICT).source == "llm" and len(client.calls) == 1


def test_a_missing_api_key_is_a_setup_error_not_a_silent_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    t = Triager(DOCS, REFERENCE, CTX, cache_dir=tmp_path / "cache")           # default client factory
    with pytest.raises(MissingApiKey):
        t.triage(D09_CLAIM, D09_VERDICT)
    assert not (tmp_path / "cache").exists()


# --- selection, estimate and spend guardrails ----------------------------------------------------------------------

def item(cid, code="", flags=(), hits=()):
    v = RuleVerdict(claim_id=cid, source="to_check", predicted_status="denied" if code else "paid",
                    predicted_code=code, review_flags=list(flags),
                    hits=[RuleHit(code=code, rule="r", evidence="e", policy_ref="p")] if code else [])
    return {"claim_id": cid}, v


def test_selection_only_picks_flagged_claims():
    items = [item("A", "D01"), item("B"), item("C", flags=["corrected_claim"])]
    assert [c["claim_id"] for c, _ in select_for_triage(items, None)] == ["A", "C"]    # clean claim B is never sent


def test_selection_is_round_robin_across_codes_and_deterministic():
    items = [item(f"A{i}", "D09") for i in range(5)] + [item("B1", "D01"), item("C1", "D03"), item("C2", "D03")]
    picked = [c["claim_id"] for c, _ in select_for_triage(items, 5)]
    assert picked == ["B1", "C1", "A0", "C2", "A1"]                                    # codes D01, D03, D09 in turn
    assert picked == [c["claim_id"] for c, _ in select_for_triage(list(reversed(items)), 5)]


def test_selection_respects_the_limit_and_zero_means_none():
    items = [item(f"A{i}", "D09") for i in range(10)]
    assert len(select_for_triage(items, 3)) == 3 and select_for_triage(items, 0) == []
    assert len(select_for_triage(items, None)) == 10


def test_estimate_counts_only_uncached_calls(tmp_path):
    t = triager(tmp_path, FakeClient(good()))
    before = t.estimate([(D09_CLAIM, D09_VERDICT)])
    assert before["calls"] == 1 and before["cached"] == 0 and before["usd"] > 0 and before["prefix_tokens"] > 0
    t.triage(D09_CLAIM, D09_VERDICT)
    after = t.estimate([(D09_CLAIM, D09_VERDICT)])
    assert after["calls"] == 0 and after["cached"] == 1 and after["usd"] == 0


def test_estimate_grows_with_the_number_of_live_calls(tmp_path):
    t = triager(tmp_path, FakeClient(good()))
    one = t.estimate([(D09_CLAIM, D09_VERDICT)])["usd"]
    many = t.estimate([(claim(claim_id=f"C{i}", units=9), D09_VERDICT) for i in range(20)])["usd"]
    assert many > one


def test_cost_math_uses_the_haiku_5_5_prices():
    assert cost_usd(1_000_000, 0, 0, 0) == 0.10 and cost_usd(0, 1_000_000, 0, 0) == 0.50
    assert cost_usd(0, 0, 1_000_000, 0) == 0.01 and cost_usd(0, 0, 0, 1_000_000) == 0.125


def test_calls_above_the_limit_need_explicit_approval():
    check_budget(llm_triage.MAX_UNAPPROVED_CALLS, approved=False)               # at the limit: fine
    with pytest.raises(BudgetError, match="--approve-cost"):
        check_budget(llm_triage.MAX_UNAPPROVED_CALLS + 1, approved=False)
    check_budget(llm_triage.MAX_UNAPPROVED_CALLS + 1, approved=True)


# --- pipeline pieces -----------------------------------------------------------------------------------------------

def test_predictions_file_has_the_requested_columns_and_blank_codes_for_paid_claims(tmp_path):
    out = tmp_path / "p.csv"
    pipeline.write_predictions([item("A", "D09"), item("B")], out)
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(df.columns) == ["claim_id", "status", "denial_code"]
    assert df.to_dict("records") == [{"claim_id": "A", "status": "denied", "denial_code": "D09"},
                                     {"claim_id": "B", "status": "paid", "denial_code": ""}]


def test_outputs_keep_the_rules_verdict_and_attach_triage_without_changing_it(tmp_path):
    outcome = triager(tmp_path, FakeClient(good(predicted_denial_code="D01"))).triage(D09_CLAIM, D09_VERDICT)
    pipeline.write_outputs([(D09_CLAIM, D09_VERDICT), (CLEAN_CLAIM, CLEAN_VERDICT)], {"C1": outcome}, tmp_path / "o")
    rows = pd.read_csv(tmp_path / "o" / "results.csv", dtype=str, keep_default_na=False).set_index("claim_id")
    assert rows.loc["C1", "predicted_code"] == "D09" and rows.loc["C1", "needs_review"] == "True"   # LLM said D01; rules win
    assert rows.loc["C1", "review_reasons"] == "code_disagrees_with_rules"
    assert rows.loc["C2", "predicted_status"] == "paid" and rows.loc["C2", "needs_review"] == "False"
    queue = json.loads((tmp_path / "o" / "review_queue.json").read_text())
    assert queue[0]["verdict"]["predicted_code"] == "D09" and queue[1]["triage"] is None


@pytest.fixture
def real_pipeline(tmp_path, monkeypatch):
    if not (DATA_DIR / "claims_to_check.csv").exists():
        pytest.skip("data/ is not available")
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    real = pipeline.Triager
    monkeypatch.setattr(pipeline, "Triager", lambda docs, ref, ctx: real(docs, ref, ctx, cache_dir=tmp_path / "cache"))
    return tmp_path


def test_pipeline_rules_only_writes_one_prediction_per_claim_without_any_llm(real_pipeline, capsys):
    out = real_pipeline / "predictions.csv"
    assert pipeline.main(["--rules-only", "--all", "--out", str(out)]) == 0
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert len(df) == 546 and df["claim_id"].is_unique and set(df["status"]) == {"paid", "denied"}
    assert ((df["status"] == "denied") == (df["denial_code"] != "")).all()
    out_text = capsys.readouterr().out
    assert "claude-haiku-5-5" not in out_text and "live calls" not in out_text         # no LLM section at all


def test_pipeline_dry_run_prints_an_estimate_and_makes_no_calls(real_pipeline, capsys):
    assert pipeline.main(["--limit", "5", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "5 flagged claims selected" in text and "estimate" in text and "claude-haiku-5-5" in text


def test_pipeline_stops_cleanly_without_an_api_key_instead_of_inventing_results(real_pipeline, capsys):
    assert pipeline.main(["--limit", "3"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out
    assert not (real_pipeline / "out" / "results.csv").exists()


def test_pipeline_refuses_a_large_run_without_cost_approval(real_pipeline, capsys):
    assert pipeline.main(["--all"]) == 2
    assert "--approve-cost" in capsys.readouterr().out
