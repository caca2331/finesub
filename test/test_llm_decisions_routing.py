"""Decision models in the catalog and the routes, and `RoleClient.decide` (the chat-condense Decisions route); the
general LLM route's group in the routes and `RoleClient.condense_targets`."""

from __future__ import annotations

import dataclasses

import pytest

from finesub.api_keys import ApiKeyEntry
from finesub.llm import llm_runtime
from finesub.llm import provider_transports as pt
from finesub.llm.client import NoEligibleTargetError, RoleClient
from finesub.llm.rate_limit import ModelRateLimiter
from finesub.llm.routing.model_catalog import load_effective_catalog, load_model_catalog
from finesub.llm.routing.model_router import ModelRouter
from finesub.llm.routing.model_routes import (
    CHAT_CONDENSE_DECISIONS,
    CHAT_CONDENSE_LLM,
    CONDENSE_TASK_GROUPS,
    ModelRouteConfigError,
    install_runtime_preferred,
    load_model_routes,
)

CALL = pt.DecisionCall(shared="s", questions=(("c1", "q"),), helps="h", no_help="n", lead="$helps/$no_help")


def _catalog(tmp_path, text: str):
    path = tmp_path / "model_catalog.toml"
    path.write_text(text, encoding="utf-8")
    return load_effective_catalog(path)


def _decision_group(routes, preset: str) -> tuple[str, ...]:
    group, _cell = routes.resolve_binding(preset, CHAT_CONDENSE_DECISIONS, "quality")
    return group.target_ids


def test_shipped_decision_rows_are_found_by_tier_not_by_model_id():
    from finesub.llm.routing.model_catalog import catalog_by_api_model_id

    rows = {e.fact_id: e for e in load_model_catalog()}
    assert rows["openai-decision-gpt-6-luna"].provider_kind == "decision_openai"
    assert rows["openai-decision-gpt-6-luna"].max_questions == 400
    assert rows["gemini-free-decision-2"].supports_native_search is False
    assert catalog_by_api_model_id()["gpt-6-luna"].fact_id == "local-codex-gpt-6-luna"


@pytest.mark.parametrize("body, message", [
    ('provider_kind = "decision_openai"\nauth_header = "cookie"\nbase_url = "https://x/v1/decisions"', "auth_header"),
    ('provider_kind = "decision_gemini"\nbase_url = "https://x"', "takes no base_url"),
    ('provider_kind = "decision_systemone"', "base_url is required"),
    ('provider_kind = "openai_compat"\nbase_url = "https://x"\nmax_questions = 5', "max_questions"),
    ('provider_kind = "decision_systemone"\nbase_url = "https://x"\nsupports_native_search = true', "cannot search"),
])
def test_a_decision_row_is_checked(tmp_path, body, message):
    with pytest.raises(ValueError, match=message):
        _catalog(tmp_path, f'[models.d]\nprovider_tier = "v"\napi_model_id = "m"\nmax_input_tokens = 1000\n{body}\n')


def test_presets_bind_the_decisions_group_except_the_agy_ones():
    routes = load_model_routes()
    assert {p for p in routes.presets if routes.binds(p, CHAT_CONDENSE_DECISIONS)} == {"default", "agy-hybrid", "fast"}
    assert _decision_group(routes, "default")[0] == "gemini-free-decision-2"
    with pytest.raises(ModelRouteConfigError):  # no fallback to the default preset's binding
        routes.resolve_binding("agy", CHAT_CONDENSE_DECISIONS, "quality")


def test_only_a_pin_that_names_the_decisions_group_moves_it():
    try:
        install_runtime_preferred({"default": "gemini-free-3_5-flash-lite"})
        routes = load_model_routes()
        assert _decision_group(routes, "default")[0] == "gemini-free-decision-2"
        install_runtime_preferred({CHAT_CONDENSE_DECISIONS: "typesafe-jev-1_14"})
        routes = load_model_routes(user_config={"preset": "agy"})
        assert _decision_group(routes, "agy") == ("typesafe-jev-1_14",)  # bound where the preset leaves it out
    finally:
        install_runtime_preferred(None)


def test_decision_and_generative_models_do_not_mix():
    with pytest.raises(ModelRouteConfigError, match="not decision models"):
        load_model_routes(user_config={"preferred_targets": {CHAT_CONDENSE_DECISIONS: "gemini-free-3_8-flash"}})
    with pytest.raises(ModelRouteConfigError, match="holds decision models"):
        load_model_routes(user_config={"preferred_targets": {"research": "gemini-free-decision-2"}})


def _client(routes, tmp_path=None) -> RoleClient:
    state = {"state_path": tmp_path / "rate-state.json"} if tmp_path is not None else {}
    return RoleClient(router=ModelRouter(routes), max_retries=0, rate_limiter=ModelRateLimiter(enabled=False, **state))


def _keys(monkeypatch, keys: dict[str, list[str]]) -> None:
    monkeypatch.setattr(llm_runtime, "_read_dotenv", lambda: {})
    monkeypatch.setattr(llm_runtime, "_get_key_entries", lambda source, env: [
        ApiKeyEntry(name=key, key=key) for key in keys.get(source, [])])


def test_decide_walks_the_group_on_a_quota_error(monkeypatch, tmp_path):
    routes = load_model_routes()
    _keys(monkeypatch, {"GEMINI_FREE": ["k1"], "GEMINI_PAID": ["k2"]})
    seen = []

    def fake(call, **kwargs):
        seen.append(kwargs)
        if kwargs["model"] == "gemini-decision-2" and kwargs["provider_tier"] == "GEMINI_FREE":
            raise RuntimeError('HTTP 429 RESOURCE_EXHAUSTED {"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}')
        return {"decision": pt.DecisionAnswers({"c1": 0.7}, 12), "usage": {"input_tokens": 12}}

    monkeypatch.setattr(llm_runtime, "decide_call", fake)
    monkeypatch.setattr("finesub.llm.routing.model_router.provider_enabled", lambda *a, **k: True)
    result = _client(routes, tmp_path).decide(CALL, estimated_input_tokens=10)
    assert result.probabilities == {"c1": 0.7} and result.fact_id == "gemini-paid-decision-2"
    assert [k["provider_tier"] for k in seen] == ["GEMINI_FREE", "GEMINI_PAID"]
    assert seen[0]["kind"] == "decision_gemini" and seen[0]["key_env"] == "GEMINI_FREE"
    outcomes = [c.get("outcome") for c in result.route_decision["candidates"]]
    assert outcomes[:2] == ["failed", "success"]


def test_decide_without_a_binding_says_so():
    routes = load_model_routes(user_config={"preset": "agy"})
    with pytest.raises(NoEligibleTargetError, match=CHAT_CONDENSE_DECISIONS):
        _client(routes).decide(CALL)
    assert _client(routes).decision_targets() == []


def test_decision_targets_are_the_rows_with_a_key_not_locked_for_the_day(monkeypatch, tmp_path):
    from finesub.llm.routing.config import ModelEndpoint

    routes = load_model_routes()
    monkeypatch.setattr("finesub.llm.routing.model_router.provider_enabled", lambda *a, **k: True)
    _keys(monkeypatch, {"GEMINI_FREE": ["k0"], "GEMINI_PAID": ["k1", "k2"], "FINESUB_KEY_TYPESAFE": ["k3"]})
    client = _client(routes, tmp_path)
    client.rate_limiter.mark_daily_exhausted(ModelEndpoint("GEMINI_FREE", "gemini-decision-2"), key_id="k0")
    client.rate_limiter.mark_daily_exhausted(ModelEndpoint("GEMINI_PAID", "gemini-decision-2"), key_id="k1")
    assert [c.target_id for c in client.decision_targets()] == ["gemini-paid-decision-2", "typesafe-jev-1_14"]


def test_decide_skips_the_rows_without_a_key_and_raises_the_real_error(monkeypatch, tmp_path):
    _keys(monkeypatch, {"GEMINI_FREE": ["k1"]})
    monkeypatch.setattr("finesub.llm.routing.model_router.provider_enabled", lambda *a, **k: True)

    def fake(call, **kwargs):
        raise RuntimeError('HTTP 429 RESOURCE_EXHAUSTED {"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}')

    monkeypatch.setattr(llm_runtime, "decide_call", fake)
    with pytest.raises(RuntimeError, match="PerDay") as caught:
        _client(load_model_routes(), tmp_path).decide(CALL)
    reasons = [c.get("reason") for c in caught.value._harness_route_decision["candidates"]]
    assert reasons[1:] == ["no_key"] * (len(reasons) - 1)


def test_decide_and_decision_targets_take_a_recorded_model_group(monkeypatch, tmp_path):
    routes = load_model_routes(user_config={"preset": "agy"})  # binds no Decisions group
    _keys(monkeypatch, {"GEMINI_FREE": ["k1"]})
    monkeypatch.setattr("finesub.llm.routing.model_router.provider_enabled", lambda *a, **k: True)
    client = _client(routes, tmp_path)
    group = "decisions-default"
    assert [c.target_id for c in client.decision_targets(group=group)] == ["gemini-free-decision-2"]
    assert client.decision_targets(group="no-such-group") == []
    # a single model named on the command line when the task began, not named on resume
    assert [c.target_id for c in client.decision_targets(group="target:gemini-free-decision-2")] == [
        "gemini-free-decision-2"]
    assert client.decision_targets(group="target:no-such-target") == []
    # nor need the shipped preset bind it: a user's own default preset may leave the condensation unbound
    default = routes.presets["default"]
    bare = dataclasses.replace(default, bindings={k: v for k, v in default.bindings.items()
                                                  if k[0] not in CONDENSE_TASK_GROUPS})
    unbound = _client(dataclasses.replace(routes, presets={**routes.presets, "default": bare}), tmp_path)
    assert [c.target_id for c in unbound.decision_targets(group=group)] == ["gemini-free-decision-2"]


def test_decide_call_runs_through_the_key_loop(monkeypatch):
    from finesub.api_keys import ApiKeyEntry

    sent = []

    def fake_decide(**kwargs):
        sent.append(kwargs)
        return pt.DecisionAnswers({"c1": 0.4}, 7)

    monkeypatch.setattr(pt, "decide", fake_decide)
    monkeypatch.setattr(llm_runtime, "_read_dotenv", lambda: {})
    monkeypatch.setattr(llm_runtime, "_get_key_entries", lambda source, env: [ApiKeyEntry(name="a", key="sk-1")])
    got = llm_runtime.decide_call(CALL, kind=pt.DECISION_SYSTEMONE, provider_tier="typesafe", model="jev",
                                  url="https://api.typesafe.ai/v1/systemone", key_env="FINESUB_KEY_TYPESAFE",
                                  retries=0)
    assert got["decision"].probabilities == {"c1": 0.4}
    assert sent[0]["url"] == "https://api.typesafe.ai/v1/systemone" and sent[0]["api_key"] == "sk-1"
    assert [a["return_code"] for a in got["_harness_api_attempts"]] == ["200"]
    gemini = llm_runtime.decide_call(CALL, kind=pt.DECISION_GEMINI, provider_tier="GEMINI_FREE",
                                     model="gemini-decision-2", retries=0)
    assert gemini["decision"].input_tokens == 7
    assert sent[1]["url"] == "https://generativelanguage.googleapis.com/v1beta/decisions"


# --- the general LLM route ----------------------------------------------------------------------------------

LITES = ("gemini-free-3_5-flash-lite", "gemini-paid-3_5-flash-lite")


def test_presets_bind_flash_lite_for_the_llm_route_except_the_agy_ones():
    routes = load_model_routes()
    assert {p for p in routes.presets if routes.binds(p, CHAT_CONDENSE_LLM)} == {"default", "agy-hybrid", "fast"}
    for preset in ("default", "agy-hybrid", "fast"):
        assert routes.resolve_binding(preset, CHAT_CONDENSE_LLM, "quality")[0].target_ids == LITES
    with pytest.raises(ModelRouteConfigError):  # no fallback to the default preset's binding
        routes.resolve_binding("agy", CHAT_CONDENSE_LLM, "quality")


def test_only_a_pin_that_names_the_llm_group_moves_it():
    try:
        install_runtime_preferred({"default": "gemini-free-3_8-flash"})
        routes = load_model_routes()
        assert routes.resolve_binding("default", CHAT_CONDENSE_LLM, "quality")[0].target_ids == LITES
        install_runtime_preferred({CHAT_CONDENSE_LLM: "local-codex-gpt-6-luna"})
        routes = load_model_routes(user_config={"preset": "agy"})
        assert routes.resolve_binding("agy", CHAT_CONDENSE_LLM, "quality")[0].target_ids == ("local-codex-gpt-6-luna",)
    finally:
        install_runtime_preferred(None)
    with pytest.raises(ModelRouteConfigError, match="holds decision models"):
        load_model_routes(user_config={"preferred_targets": {CHAT_CONDENSE_LLM: "gemini-free-decision-2"}})


def test_condense_targets_are_the_rows_with_a_key_not_locked_for_the_day(monkeypatch, tmp_path):
    from finesub.llm.routing.config import ModelEndpoint

    monkeypatch.setattr("finesub.llm.routing.model_router.provider_enabled", lambda *a, **k: True)
    _keys(monkeypatch, {"GEMINI_FREE": ["k0"], "GEMINI_PAID": ["k1"]})
    client = _client(load_model_routes(), tmp_path)
    assert [c.target_id for c in client.condense_targets()] == list(LITES)
    client.rate_limiter.mark_daily_exhausted(ModelEndpoint("GEMINI_FREE", "gemini/gemini-3.5-flash-lite"), key_id="k0")
    assert [c.target_id for c in client.condense_targets()] == ["gemini-paid-3_5-flash-lite"]
    _keys(monkeypatch, {})
    assert client.condense_targets() == []
    assert _client(load_model_routes(user_config={"preset": "agy"})).condense_targets() == []


def test_under_the_test_profile_the_llm_route_is_the_test_target(monkeypatch, tmp_path):
    monkeypatch.setattr("finesub.llm.routing.model_router.provider_enabled", lambda *a, **k: True)
    _keys(monkeypatch, {"GEMINI_FREE": ["k0"], "GEMINI_PAID": ["k1"]})
    client = _client(load_model_routes(), tmp_path)
    client.test_profile = True
    targets = client.condense_targets()
    assert [c.target_id for c in targets] == ["gemini-free-3_5-flash-lite"]
    # The task records the group walked, and a resume (or the call itself) finds it again.
    assert targets[0].group_id == "condense-llm-default"
    assert [c.target_id for c in client.condense_targets(group=targets[0].group_id)] == ["gemini-free-3_5-flash-lite"]
    assert client._bound(CHAT_CONDENSE_LLM, targets[0].group_id) is not None


def test_the_llm_route_takes_a_recorded_model_group(monkeypatch, tmp_path):
    from finesub.llm.routing.config import LLMRole

    _keys(monkeypatch, {"GEMINI_FREE": ["k0"]})
    monkeypatch.setattr("finesub.llm.routing.model_router.provider_enabled", lambda *a, **k: True)
    client = _client(load_model_routes(user_config={"preset": "agy"}), tmp_path)  # binds no LLM-route group
    assert [c.target_id for c in client.condense_targets(group="condense-llm-default")] == [LITES[0]]
    router, config = client._bound(CHAT_CONDENSE_LLM, "condense-llm-default")
    assert [c.target_id for c in router.plan(config).candidates] == list(LITES)
    assert [c.target_id for c in client.condense_targets(group="target:gemini-free-3_5-flash-lite")] == [LITES[0]]
    with pytest.raises(NoEligibleTargetError, match="no-such-group"):
        client.complete(LLMRole.GENERAL_CAPABLE, [{"role": "user", "content": "x"}], task_group=CHAT_CONDENSE_LLM,
                        model_group="no-such-group")


# --- the literal match as a group's last member ---------------------------------------------------------------


def test_the_shipped_condensation_groups_end_in_the_literal_match(tmp_path):
    routes = load_model_routes()
    assert routes.model_groups["decisions-default"].ends_in_literal
    assert routes.model_groups["condense-llm-default"].ends_in_literal
    assert "literal" not in routes.model_groups["condense-llm-default"].target_ids, "never walked as a target"
    client = _client(routes, tmp_path)
    assert client.condense_ends_in_literal(CHAT_CONDENSE_DECISIONS)
    assert client.condense_ends_in_literal(CHAT_CONDENSE_LLM, group="condense-llm-default")
    assert not client.condense_ends_in_literal(CHAT_CONDENSE_LLM, group="target:gemini-free-3_5-flash-lite")
    assert not _client(load_model_routes(user_config={"preset": "agy"})).condense_ends_in_literal(CHAT_CONDENSE_LLM)


@pytest.mark.parametrize("targets", [["literal", "gemini-free-3_5-flash-lite"], ["literal"],
                                     ["gemini-free-3_5-flash-lite", "literal", "gemini-paid-3_5-flash-lite"]])
def test_the_literal_match_is_only_a_last_member_after_a_model(targets):
    with pytest.raises(ModelRouteConfigError, match="can only be the last member"):
        load_model_routes(user_config={"model_groups": {"mine": {"targets": targets}}})


def test_only_a_condensation_cell_binds_a_group_that_ends_in_the_literal_match():
    mine = {"model_groups": {"mine": {"targets": ["gemini-free-3_5-flash-lite", "literal"]}}}
    routes = load_model_routes(user_config={**mine, "preferred_targets": {CHAT_CONDENSE_LLM: "mine"}})
    assert routes.resolve_binding("default", CHAT_CONDENSE_LLM, "quality")[0].ends_in_literal
    with pytest.raises(ModelRouteConfigError, match="ends in 'literal'"):
        load_model_routes(user_config={**mine, "preferred_targets": {"research": "mine"}})


def test_no_target_takes_the_literal_match_s_name(tmp_path):
    from finesub.llm.routing.model_routes import _routes_path

    shipped = _routes_path().read_text(encoding="utf-8")
    routes = tmp_path / "model_routes.toml"
    routes.write_text(shipped + '\n[targets.literal]\nbackend = "gemini_rest"\nfact = "gemini-free-3_8-flash"\n'
                      'enabled_by = "GEMINI_FREE"\n', encoding="utf-8")
    with pytest.raises(ModelRouteConfigError, match="'literal' is reserved"):
        load_model_routes(routes)
