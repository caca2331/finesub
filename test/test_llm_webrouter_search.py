"""Offline checks for the opt-in local name checker. The WebRouter command is faked; nothing is downloaded."""

from __future__ import annotations

from dataclasses import replace
import inspect
import json
import subprocess
import tempfile
from types import SimpleNamespace

import pytest

from finesub import api_keys
from finesub.llm.knowledge import name_check, webrouter_search
from . import test_llm_knowledge_name_check as checks

KEY_NAMES = ("NIMBLE_API_KEY", "TAVILY_API_KEY", "EXA_API_KEY", "YOU_API_KEY", "PARALLEL_API_KEY", "KEENABLE_API_KEY")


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
    monkeypatch.setattr(webrouter_search, "_prepared", False)
    return config


@pytest.fixture
def backend(enabled, monkeypatch):
    """Every search the fake `uvx` was asked to run: (argv, subprocess options)."""

    calls = []

    def run(args, **options):
        if args[-1] == "--version":
            return subprocess.CompletedProcess(args, 0, b"webrouter 0.19.0\n", b"")
        calls.append((args, options))
        query = args[-1]
        if query == "failure":
            return subprocess.CompletedProcess(args, 1, b"", b'{"error": {"message": "private detail"}}')
        if query == "slow":
            raise subprocess.TimeoutExpired(args, options["timeout"])
        if query == "garbled":
            return subprocess.CompletedProcess(args, 0, b"not json", b"")
        hits = [] if query == "empty" else [{"title": "Bad", "url": "file:///ignored"},
                                            {"title": "Source", "url": "https://example.org/page",
                                             "description": "Evidence"}]
        return subprocess.CompletedProcess(args, 0, json.dumps({"provider": "nimble", "results": hits}).encode(), b"")

    monkeypatch.setattr(webrouter_search, "_uvx", lambda: "/fake/uvx")
    monkeypatch.setattr(webrouter_search.subprocess, "run", run)
    return calls


def test_default_off_and_setup_failures(enabled, monkeypatch):
    assert not api_keys.provider_enabled("webrouter", config={})
    assert api_keys.provider_enabled("tavily", config={})
    monkeypatch.setattr(webrouter_search, "_uvx", lambda: None)
    route, reason = name_check.name_check_route(_LocalModel())
    assert route is None and reason == webrouter_search.NO_UV
    monkeypatch.setattr(webrouter_search, "_uvx", lambda: "/fake/uvx")
    monkeypatch.setattr(webrouter_search.subprocess, "run",
                        lambda args, **options: subprocess.CompletedProcess(args, 0, b"webrouter 0.18.0\n", b""))
    assert name_check.name_check_route(_LocalModel())[1] == webrouter_search.SETUP_FAILED
    enabled.unlink()
    assert name_check.name_check_route(_LocalModel())[1].startswith("没有能自己联网")


def test_never_imports_the_library():
    # WebRouter runs only as a separate process, never imported.
    assert "import web_router" not in inspect.getsource(webrouter_search)


def test_native_and_keyed_routes_stay_first(backend, monkeypatch):
    native = SimpleNamespace(ensure_eligible_target=lambda *args, **kwargs: None)
    assert name_check.name_check_route(native)[0] == name_check.NATIVE_ROUTE
    monkeypatch.setenv("TAVILY_KEYS", "test-only")
    route, _ = name_check.name_check_route(_LocalModel())
    assert route.kind == "local" and not route.search_only and route.search.tavily_entries
    assert not backend


def test_search_only_session_runs_the_pinned_command_without_keys(tmp_path, backend, monkeypatch):
    for name in KEY_NAMES:
        monkeypatch.setenv(name, "unused-test-value")
    repo = checks._seed(tmp_path)
    claims = checks.build_claims(repo.store, ["C"], clues={"C": [{"url": "https://example.org/clue"}]})
    model = _LocalModel(checks._queries("n1|Term", "n1|term"),
                        checks._answer({"id": "n1", "verdict": "confirmed", "url": "https://example.org/page"}),
                        retrieval="none")
    route, _ = name_check.name_check_route(model)
    result = name_check.run_name_check_session(claims, client=model, route=replace(route, count_tokens=len))
    assert result.search["pages"] == 0 and result.rows[0]["url"] == "https://example.org/page"
    assert [args[-1] for args, _ in backend] == ["Term"]
    args, options = backend[0]
    assert args[:6] == ["/fake/uvx", "--python", ">=3.11", "--from", "webrouter==0.19.0", "webrouter"]
    assert args[6:10] == ["search", "-n", "5", "--no-data-apis"] and args[-2] == "--"
    assert 0 < float(args[args.index("--timeout") + 1]) <= 6
    assert options["cwd"] == tempfile.gettempdir() and options["stdin"] is subprocess.DEVNULL
    assert not set(KEY_NAMES) & set(options["env"]) and "unused-test-value" not in options["env"].values()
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


@pytest.mark.parametrize("query", ["empty", "failure", "slow", "garbled", "see https://example.org/clue"])
def test_no_material_stays_unanswered(tmp_path, backend, query):
    repo = checks._seed(tmp_path)
    claims = checks.build_claims(repo.store, ["C"])
    model = _LocalModel(checks._queries("n1|" + query), retrieval="none")
    route, _ = name_check.name_check_route(model)
    result = name_check.run_name_check_session(claims, client=model, route=replace(route, count_tokens=len))
    assert not result.rows and result.problems == {"n1": "no_material"}
    assert len(backend) == (0 if "https:" in query else 1)


def test_batch_budget_and_errors_without_command_output(enabled, backend, monkeypatch):
    route, _ = name_check.name_check_route(_LocalModel())
    times = iter([0, 19, 21])
    monkeypatch.setattr(webrouter_search, "time", SimpleNamespace(monotonic=lambda: next(times, 21)))
    results = route.search.search_many(["failure", "later"])
    assert len(backend) == 1
    args, options = backend[0]
    assert args[args.index("--timeout") + 1] == "1" and options["timeout"] == 1 + webrouter_search.PROCESS_SLACK_SECONDS
    assert "private" not in results[0].error and "退出码 1" in results[0].error
    assert "超时" in results[1].error
    enabled.unlink()
    assert not route.search.search_many(["disabled"])[0].ok and len(backend) == 1


@pytest.mark.parametrize("setting, inherited, expected", [
    ("", True, {"HTTPS_PROXY": "http://ambient:1"}),
    ('[api]\nproxy = "direct"\n', False, {"NO_PROXY": "*"}),
    ('[api]\nproxy = "http://127.0.0.1:7890"\n', False,
     {"HTTPS_PROXY": "http://127.0.0.1:7890", "HTTP_PROXY": "http://127.0.0.1:7890"}),
])
def test_proxy_follows_api_setting(enabled, backend, monkeypatch, setting, inherited, expected):
    monkeypatch.setenv("HTTPS_PROXY", "http://ambient:1")
    enabled.write_text("[providers]\nwebrouter = true\n" + setting, encoding="utf-8")
    route, _ = name_check.name_check_route(_LocalModel())
    assert route.search.search_many(["term"])[0].ok
    env = backend[0][1]["env"]
    assert {name: env[name] for name in expected} == expected
    assert (env.get("HTTPS_PROXY") == "http://ambient:1") is inherited


def test_disabled_exa_or_tavily_keeps_webrouter_off(enabled, backend):
    # The command cannot leave a service out of its keyless order, so the route is not used at all.
    enabled.write_text("[providers]\nwebrouter = true\nexa = false\n", encoding="utf-8")
    assert name_check.name_check_route(_LocalModel()) == (None, webrouter_search.SKIPPED_SERVICES)
    enabled.write_text("[providers]\nwebrouter = true\n", encoding="utf-8")
    route, _ = name_check.name_check_route(_LocalModel())
    enabled.write_text("[providers]\nwebrouter = true\ntavily = false\n", encoding="utf-8")
    assert route.search.search_many(["term"])[0].error == webrouter_search.SKIPPED_SERVICES
    assert not backend
