from __future__ import annotations

import json

import httpx
import pytest

from finesub.llm import provider_transports as pt

CALL = pt.DecisionCall(shared="input", questions=(("c1", "Q one"), ("c7", "Q seven")), helps="it helps",
                       no_help="it does not", lead="Yes means: $helps. No means: $no_help.")


def test_gemini_body_puts_the_criteria_in_each_questions_field():
    body = pt.decision_body(pt.DECISION_GEMINI, "gemini-decision-1", CALL)
    assert body == {"model": "gemini-decision-1", "input": "input", "questions": {
        "c1": {"type": "noul", "criteria": {"true_description": "it helps", "false_description": "it does not"},
               "instructions": "Q one"},
        "c7": {"type": "noul", "criteria": {"true_description": "it helps", "false_description": "it does not"},
               "instructions": "Q seven"}}}


def test_systemone_and_openai_append_the_criteria_to_the_question():
    s1 = pt.decision_body(pt.DECISION_SYSTEMONE, "jev-1.14", CALL)
    assert s1["state"] == "input"
    assert s1["questions"]["c1"] == {"type": "noul",
                                     "instructions": "Q one Yes means: it helps. No means: it does not."}
    oa = pt.decision_body(pt.DECISION_OPENAI, "gpt-6-luna", CALL, url="https://example.openai.azure.com/openai/v1/decisions")
    assert oa["input"] == "input"
    assert oa["questions"][1] == {"type": "predicate", "name": "c7",
                                  "instructions": "Q seven Yes means: it helps. No means: it does not."}
    assert "prompt_cache_options" not in oa


def test_only_openais_own_api_is_asked_not_to_cache():
    body = pt.decision_body(pt.DECISION_OPENAI, "gpt-6-luna", CALL, url="https://api.openai.com/v1/decisions")
    assert body["prompt_cache_options"] == {"mode": "explicit"}


def test_headers_follow_the_rows_auth_header():
    assert pt.decision_headers(pt.DECISION_GEMINI, "k")["x-goog-api-key"] == "k"
    assert pt.decision_headers(pt.DECISION_OPENAI, "k")["Authorization"] == "Bearer k"
    assert pt.decision_headers(pt.DECISION_SYSTEMONE, "k", "api-key")["api-key"] == "k"
    assert pt.decision_headers(pt.DECISION_SYSTEMONE, "k", "x-api-key")["x-api-key"] == "k"


def test_answers_by_dialect_skip_refusals_and_missing():
    gemini = {"answers": {"c1": {"type": "noul", "noul": 0.25, "confidence": 0.75}, "c7": {"type": "noul"}},
              "usage": {"total_input_tokens": 123, "total_output_tokens": 0}}
    assert pt.decision_answers(pt.DECISION_GEMINI, gemini) == pt.DecisionAnswers({"c1": 0.25}, 123)
    s1 = {"answers": {"c1": {"noul": 0.5}, "c7": {"type": "refusal"}}, "usage": {"input_tokens": 9}}
    assert pt.decision_answers(pt.DECISION_SYSTEMONE, s1) == pt.DecisionAnswers({"c1": 0.5}, 9)
    oa = {"answers": [{"type": "predicate", "name": "c1", "probability": 0.9}, {"type": "refusal", "name": "c7"}],
          "usage": {"input_tokens": 40}}
    assert pt.decision_answers(pt.DECISION_OPENAI, oa) == pt.DecisionAnswers({"c1": 0.9}, 40)


def _error(status: int, payload) -> pt.ProviderHTTPError:
    response = httpx.Response(status, content=json.dumps(payload).encode(), request=httpx.Request("POST", "https://x"))
    return pt.ProviderHTTPError(f"HTTP {status}", response)


def test_a_400_with_a_blocked_code_is_blocked():
    assert pt.decision_blocked(_error(400, {"error": {"code": "prohibited_content", "message": "no"}}))
    assert not pt.decision_blocked(_error(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT"}}))
    assert not pt.decision_blocked(_error(429, {"error": {"code": "safety"}}))


class _Client:
    def __init__(self, response: httpx.Response, seen: list) -> None:
        self.response, self.seen = response, seen

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def post(self, url, headers, content):
        self.seen.append((url, headers, json.loads(content)))
        return self.response


def test_decide_posts_to_the_dialects_url_and_raises_on_errors(monkeypatch):
    seen: list = []
    ok = httpx.Response(200, json={"answers": {"c1": {"noul": 0.3}}, "usage": {"total_input_tokens": 5}})
    monkeypatch.setattr(pt, "llm_http_client", lambda *a, **k: _Client(ok, seen))
    url = "https://generativelanguage.googleapis.com/v1beta/decisions"
    got = pt.decide(kind=pt.DECISION_GEMINI, url=url, api_key="k", model="gemini-decision-1", call=CALL)
    assert got.probabilities == {"c1": 0.3} and seen[0][0] == url
    bad = httpx.Response(429, text="slow down", request=httpx.Request("POST", "https://x"))
    monkeypatch.setattr(pt, "llm_http_client", lambda *a, **k: _Client(bad, seen))
    with pytest.raises(pt.ProviderHTTPError) as caught:
        pt.decide(kind=pt.DECISION_SYSTEMONE, url="https://api.typesafe.ai/v1/systemone", api_key="k",
                  model="jev-1.14", call=CALL)
    assert caught.value.status_code == 429 and seen[1][0] == "https://api.typesafe.ai/v1/systemone"
