"""Offline checks for the opt-in local name checker, including installs without WebRouter."""

from __future__ import annotations

from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from finesub import api_keys
from finesub.llm.knowledge import name_check, webrouter_search
from . import test_llm_knowledge_name_check as checks


class _LocalModel(checks._Answering):
    def ensure_eligible_target(self, role, *, native_search, task_group):
        if native_search:
            raise RuntimeError("No native search")


@pytest.fixture
def enabled(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text("[providers]\nwebrouter = true\n", encoding="utf-8")
    monkeypatch.setenv("FINESUB_CONFIG_FILE", str(config))
    monkeypatch.setenv("FINESUB_ENV_FILE", str(tmp_path / "absent.env"))
    for key in ("EXA_KEYS", "GEMINI_FREE", "TAVILY_KEYS"):
        monkeypatch.delenv(key, raising=False)
    return config


@pytest.fixture
def backend(enabled, monkeypatch):
    calls = []
    chain = (("nimble", {"allow_keyless": True}), ("tavily", {"allow_keyless": True}), ("exa-mcp", {}))

    class Router:
        def __init__(self, *, use_environment, provider_config):
            assert use_environment is False
            self.config = provider_config

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def search(self, query, **kwargs):
            calls.append((query, kwargs, self.config))
            if query == "failure":
                raise TimeoutError("private exception detail")
            hit = SimpleNamespace(title="Source", url="https://example.org/page", description="Evidence")
            bad = SimpleNamespace(title="Bad", url="file:///ignored", description="")
            return SimpleNamespace(provider="nimble", results=[] if query == "empty" else [bad, hit])

    monkeypatch.setitem(sys.modules, "web_router", SimpleNamespace(WebRouter=Router, __version__="0.19.0"))
    monkeypatch.setitem(sys.modules, "web_router.constants", SimpleNamespace(AUTO_KEYLESS=chain))
    return calls


def test_default_off_and_unavailable_extra(enabled, monkeypatch):
    assert not api_keys.provider_enabled("webrouter", config={})
    assert api_keys.provider_enabled("tavily", config={})
    monkeypatch.setitem(sys.modules, "web_router", None)
    route, reason = name_check.name_check_route(_LocalModel())
    assert route is None and "WebRouter" in reason
    monkeypatch.setitem(sys.modules, "web_router", SimpleNamespace(__version__="0.18.0"))
    assert "0.19.0" in name_check.name_check_route(_LocalModel())[1]
    enabled.unlink()
    assert name_check.name_check_route(_LocalModel())[1].startswith("没有能自己联网")


def test_native_and_keyed_routes_stay_first(backend, monkeypatch):
    native = SimpleNamespace(ensure_eligible_target=lambda *args, **kwargs: None)
    assert name_check.name_check_route(native)[0] == name_check.NATIVE_ROUTE
    monkeypatch.setenv("TAVILY_KEYS", "test-only")
    route, _ = name_check.name_check_route(_LocalModel())
    assert route.kind == "local" and not route.search_only and route.search.tavily_entries
    assert not backend


def test_search_only_session_uses_citations_without_fetching_clues(tmp_path, backend):
    repo = checks._seed(tmp_path)
    claims = checks.build_claims(repo.store, ["C"], clues={"C": [{"url": "https://example.org/clue"}]})
    model = _LocalModel(checks._queries("n1|Term", "n1|term"),
                        checks._answer({"id": "n1", "verdict": "confirmed", "url": "https://example.org/page"}),
                        retrieval="none")
    route, _ = name_check.name_check_route(model)
    result = name_check.run_name_check_session(claims, client=model, route=replace(route, count_tokens=len))
    assert result.search["pages"] == 0 and result.rows[0]["url"] == "https://example.org/page"
    assert [call[0] for call in backend] == ["Term"]
    _, options, _ = backend[0]
    assert options["data_apis"] is False and options["max_results"] == 5 and 0 < options["timeout"] <= 6
    material = model.sent[1][-1]["content"]
    assert "webrouter/nimble" in material and "Evidence" in material and "file:///" not in material


def test_search_only_step_saves_evidence_without_following_redirects(tmp_path, backend, monkeypatch):
    repo = checks._seed(tmp_path / "kb")
    monkeypatch.setattr("finesub.llm.web_search.follow_search_redirect", lambda url: pytest.fail(url))
    monkeypatch.setattr("finesub.llm.token_budget.default_token_counter",
                        lambda **kwargs: SimpleNamespace(count_text=len))
    model = _LocalModel(checks._queries("n1|Term"),
                        checks._answer({"id": "n1", "verdict": "confirmed", "url": "https://example.org/page"}),
                        retrieval="none")
    record = checks._record("克鲁斯尼克", url="https://vertexaisearch.cloud.google.com/r/1")
    summary = checks.name_check_step.run_name_check_step(
        knowledge_root=repo.root, artifact_dir=tmp_path / "art", task_id="term", client=model, records=[record])
    assert summary["route"] == "local" and summary["batches"][0]["status"] == "booked"
    assert checks._zh_evidence(repo, "U") and len(backend) == 1


@pytest.mark.parametrize("query", ["empty", "failure", "see https://example.org/clue"])
def test_no_material_stays_unanswered(tmp_path, backend, query):
    repo = checks._seed(tmp_path)
    claims = checks.build_claims(repo.store, ["C"])
    model = _LocalModel(checks._queries("n1|" + query), retrieval="none")
    route, _ = name_check.name_check_route(model)
    result = name_check.run_name_check_session(claims, client=model, route=replace(route, count_tokens=len))
    assert not result.rows and result.problems == {"n1": "no_material"}
    assert len(backend) == (0 if "https:" in query else 1)


def test_batch_budget_and_disabled_providers(enabled, backend, monkeypatch):
    enabled.write_text('[providers]\nwebrouter = true\nexa = false\ntavily = false\n[api]\nproxy = "direct"\n',
                       encoding="utf-8")
    route, _ = name_check.name_check_route(_LocalModel())
    times = iter([0, 18, 19])
    monkeypatch.setattr(webrouter_search, "time", SimpleNamespace(monotonic=lambda: next(times, 21)))
    results = route.search.search_many(["failure", "later"])
    assert len(backend) == 1
    _, options, config = backend[0]
    assert options["timeout"] == 1
    assert config["auto"]["chain"] == [("nimble", {"allow_keyless": True})]
    assert "private" not in results[0].error and "TimeoutError" in results[0].error
    assert "超时" in results[1].error
    enabled.unlink()
    assert not route.search.search_many(["disabled"])[0].ok and len(backend) == 1


def test_installed_keyless_chain_honors_disabled_providers_and_ignores_keys(enabled, monkeypatch):
    """Exercise the optional package without making any network requests."""
    import httpx

    pytest.importorskip("web_router")
    for name in ("NIMBLE_API_KEY", "TAVILY_API_KEY", "EXA_API_KEY", "YOU_API_KEY",
                 "PARALLEL_API_KEY", "KEENABLE_API_KEY"):
        monkeypatch.setenv(name, "unused-test-value")
    sent = []

    def refuse(self, request, **kwargs):
        sent.append(request)
        return httpx.Response(400, request=request, json={"message": "offline"})

    monkeypatch.setattr(httpx.Client, "send", refuse)
    route, _ = name_check.name_check_route(_LocalModel())
    assert not route.search.search_many(["term"])[0].ok
    hosts = {request.url.host for request in sent}
    assert hosts == {"sdk.nimbleway.com", "api.tavily.com", "api.you.com", "mcp.exa.ai",
                     "search.parallel.ai", "api.keenable.ai"}
    for request in sent:
        assert "unused-test-value" not in str((request.url, request.headers.raw, request.content))
    sent.clear()
    enabled.write_text("[providers]\nwebrouter = true\nexa = false\ntavily = false\n", encoding="utf-8")
    assert not route.search.search_many(["term"])[0].ok
    assert {request.url.host for request in sent} == hosts - {"api.tavily.com", "mcp.exa.ai"}
