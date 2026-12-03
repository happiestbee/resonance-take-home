"""Evaluator tests: the AI-triage scoring and sampling (hand-built, pure), then end-to-end runs of the evaluator
CLI on the real data pack (skipped when data/ is absent). LLM runs use a fake client: no network, $0."""
import json

import pandas as pd
import pytest

from src import evaluator
from src.evaluator import (check_llm_targets, ensure_split, llm_eval_sample, precedence_evidence, run_llm_eval,
                           score_triage)
from src.loader import DATA_DIR, load_all
from src.rules import OBSERVED_PAIRS, RuleHit, RuleVerdict, replay
from tests.test_llm_triage import FakeClient, good

needs_data = pytest.mark.skipif(not (DATA_DIR / "claims_history.csv").exists(), reason="data/ is not available")


# --- scoring the AI triage ------------------------------------------------------------------------------

def rec(cid="C1", actual="D09", rules="D09", model="D09", cited="PY01 manual §4.3", ref="PY01 manual §4.3",
        source="llm", reasons="", review=False, confidence=0.9, opaque=False, payer="PY01", cost=0.0005, hits="D09"):
    return {"claim_id": cid, "payer_id": payer, "actual": actual, "opaque": opaque, "rules_code": rules,
            "model_code": model, "hit_codes": hits, "governing_ref": ref, "cited": cited, "confidence": confidence,
            "requires_review": review, "review_reasons": reasons, "source": source, "cost_usd": cost}


def test_a_clean_run_scores_perfectly_and_sums_the_cost():
    m = score_triage([rec(), rec(cid="C2")])
    assert (m["claims"], m["live_calls"], m["fallbacks"]) == (2, 2, 0)
    assert m["parsed_rate"] == m["citation_valid_rate"] == m["agrees_with_rules_rate"] == m["model_code_accuracy"] == 1.0
    assert m["disagreements"] == [] and m["cost_usd_this_run"] == 0.001
    assert m["bulletin_citation_rate"] is None and check_llm_targets(m) == []   # no bulletin claim: not scored, not failed


def test_fallbacks_are_counted_but_left_out_of_the_model_rates():
    m = score_triage([rec(), rec(cid="C2", source="fallback", reasons="llm_unavailable", review=True, confidence=0.0)])
    assert m["parsed_rate"] == 0.5 and m["fallbacks"] == 1
    assert m["counts"]["citation_valid_rate"]["n"] == 1 and m["review_rate"] == 0.5
    assert "parsed_rate" in " ".join(check_llm_targets(m))


def test_a_bulletin_governed_claim_must_cite_that_payers_bulletin():
    b = dict(ref="PY01 bulletin 2026-07", actual="D03", rules="D03", model="D03", hits="D03")
    m = score_triage([rec(cited="PY01 bulletin 2026-07", **b), rec(cid="C2", cited="PY01 manual §6.1", **b),
                      rec(cid="C3", cited="PY02 bulletin 2026-08", reasons="invalid_citation", **b)])
    assert m["counts"]["bulletin_citation_rate"] == {"rate": 0.3333, "n": 3, "hits": 1}
    assert m["citation_valid_rate"] == 0.6667 and m["cites_rules_source_rate"] == 0.3333
    assert any("bulletin_citation_rate" in f for f in check_llm_targets(m))


def test_each_disagreement_says_who_the_payer_agreed_with():
    m = score_triage([
        rec(cid="R", rules="D10", model="D09", actual="D10", hits="D10,D09"),
        rec(cid="M", rules="D10", model="D09", actual="D09", hits="D10,D09"),
        rec(cid="N", rules="D10", model="D09", actual="D03", hits="D10,D09,D03"),
        rec(cid="O", rules="D10", model="D09", actual="D99", opaque=True),
        rec(cid="P", rules="D06", model="NONE", actual="PAID", hits="D06")])
    assert {d["claim_id"]: d["right"] for d in m["disagreements"]} == {
        "R": "rules", "M": "model", "N": "neither", "O": "unknown (opaque D99)", "P": "model"}
    assert m["agrees_with_rules_rate"] == 0.0
    assert m["counts"]["model_code_accuracy"] == {"rate": 0.5, "n": 4, "hits": 2}        # the opaque D99 is left out
    assert m["rules_code_accuracy_same_claims"] == 0.25


def test_confidence_is_reported_separately_for_right_and_wrong_answers():
    m = score_triage([rec(confidence=0.9), rec(cid="C2", model="D07", actual="D09", confidence=0.6)])
    assert m["mean_confidence_when_model_right"] == 0.9 and m["mean_confidence_when_model_wrong"] == 0.6


# --- the evaluation sample ---------------------------------------------------------------------------------

def verdict(cid, codes, ref="PY01 manual §4.3"):
    hits = [RuleHit(code=c, rule="r", evidence="e", policy_ref=ref if i == 0 else "x") for i, c in enumerate(codes)]
    return {"claim_id": cid}, RuleVerdict(claim_id=cid, source="history", predicted_status="denied" if codes else "paid",
                                          predicted_code=codes[0] if codes else "", hits=hits, review_flags=[])


ITEMS = [verdict("S1", ["D09"]), verdict("S2", ["D09"]), verdict("S3", ["D09"]), verdict("M1", ["D09", "D07"]),
         verdict("B1", ["D03"], ref="PY01 bulletin 2026-07"), verdict("CLEAN", [])]
LABELS = {"S1": "D09", "S2": "D09", "S3": "D09", "M1": "D09", "B1": "D03", "CLEAN": "PAID"}


def test_the_sample_takes_hard_cases_first_and_never_a_claim_nothing_flagged():
    picked = [c["claim_id"] for c, _ in llm_eval_sample(ITEMS, LABELS, 3)]
    assert picked[:2] == ["B1", "M1"] and picked[2].startswith("S")                      # bulletin, multi-hit, single
    everything = [c["claim_id"] for c, _ in llm_eval_sample(ITEMS, LABELS, None)]
    assert sorted(everything) == ["B1", "M1", "S1", "S2", "S3"]                           # CLEAN is not flagged


def test_the_sample_is_deterministic():
    assert llm_eval_sample(ITEMS, LABELS, 4) == llm_eval_sample(ITEMS, LABELS, 4)


# --- end to end on the real data pack ------------------------------------------------------------------------

@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, "OUTPUT_DIR", tmp_path / "out")
    return tmp_path / "out"


@needs_data
def test_observed_precedence_pairs_are_exactly_what_the_dev_claims_show():
    pack = load_all()
    split = ensure_split(pack.history)
    dev = pack.history[pack.history["claim_id"].isin(set(split.loc[split["split"] == "dev", "claim_id"]))]
    found = precedence_evidence(dev, replay(pack))
    assert {p: frozenset(c) for p, c in found.items()} == OBSERVED_PAIRS


@needs_data
def test_the_split_report_passes(capsys):
    assert evaluator.main(["--split-report"]) == 0
    assert "OK: row counts" in capsys.readouterr().out


@needs_data
def test_the_dev_backtest_meets_every_target_and_writes_its_metrics(out_dir, capsys):
    assert evaluator.main(["--rules-only", "--split", "dev", "--check-targets"]) == 0
    assert "TARGETS MET" in capsys.readouterr().out
    m = json.loads((out_dir / "metrics_dev.json").read_text())
    assert set(m) == {"production", "free_running"} and m["production"]["claims"] == 2679
    assert len(pd.read_csv(out_dir / "results_dev.csv")) == 2679


@needs_data
def test_the_eval_split_is_scored_once(out_dir, capsys):
    out_dir.mkdir()
    (out_dir / "metrics_eval.json").write_text("{}")
    assert evaluator.main(["--rules-only", "--split", "eval"]) == 2
    assert "refusing to re-run" in capsys.readouterr().out and (out_dir / "metrics_eval.json").read_text() == "{}"


@needs_data
def test_the_ai_evaluation_scores_a_sample_and_never_shows_the_model_the_answer(out_dir, tmp_path, capsys):
    fake = FakeClient(good())
    assert run_llm_eval("dev", 6, False, False, False, client_factory=lambda: fake, cache_dir=tmp_path / "cache") == 0
    assert len(fake.calls) == 6
    m = json.loads((out_dir / "llm_metrics_dev.json").read_text())
    assert m["claims"] == 6 and m["live_calls"] == 6 and m["parsed_rate"] == 1.0
    assert len(pd.read_csv(out_dir / "llm_results_dev.csv")) == 6
    history = load_all().history.set_index("claim_id")
    for call in fake.calls:
        payload = json.loads(call["messages"][0]["content"])
        assert not {"status", "denial_code", "remark", "paid_amount", "outcome"} & set(payload["claim"])
        remark = history.loc[payload["claim"]["claim_id"], "remark"]
        assert not remark or remark not in call["messages"][0]["content"]                # the payer's words never leak
    assert "disagreement" in capsys.readouterr().out or m["disagreements"] == []


@needs_data
def test_a_repeat_ai_evaluation_is_served_from_the_cache(out_dir, tmp_path):
    run_llm_eval("dev", 3, False, False, False, client_factory=lambda: FakeClient(good()), cache_dir=tmp_path / "cache")

    def no_client():
        raise AssertionError("a cached run must not create an API client")
    assert run_llm_eval("dev", 3, False, False, False, client_factory=no_client, cache_dir=tmp_path / "cache") == 0
    m = json.loads((out_dir / "llm_metrics_dev.json").read_text())
    assert m["cache_hits"] == 3 and m["live_calls"] == 0 and m["cost_usd_this_run"] == 0


@needs_data
def test_the_ai_evaluation_dry_run_prints_an_estimate_and_calls_nothing(out_dir, tmp_path, capsys):
    def no_client():
        raise AssertionError("a dry run must not create an API client")
    assert run_llm_eval("dev", 40, True, False, False, client_factory=no_client, cache_dir=tmp_path / "cache") == 0
    assert "40 live calls" in capsys.readouterr().out and not out_dir.exists()


@needs_data
def test_the_ai_evaluation_needs_approval_above_fifty_calls(out_dir, tmp_path, capsys):
    fake = FakeClient(good())
    assert run_llm_eval("dev", 60, False, False, False, client_factory=lambda: fake, cache_dir=tmp_path / "cache") == 2
    assert "--approve-cost" in capsys.readouterr().out and fake.calls == []


@needs_data
def test_the_ai_evaluation_stops_cleanly_without_an_api_key(out_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert run_llm_eval("dev", 2, False, False, False, cache_dir=tmp_path / "cache") == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out and not out_dir.exists()
