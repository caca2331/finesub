"""Capability table -> role chain join: startup check and runtime filtering."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from finesub import config as app_config
from finesub.reporting import NullReporter, reporting_to
from finesub import api_keys
from finesub.llm.routing import capabilities
from finesub.llm.routing.capabilities import (
    CapabilityUnavailableError,
    ChainRequirement,
    endpoint_supports,
    refuse_unmet_capabilities,
    required_chains,
    usable_endpoints,
    validate_profile_capabilities,
)
from finesub.llm.client import LLMCallResult, RoleClient
from finesub.llm.media_upload import UploadedFileRef
from finesub.llm.routing.config import (
    GEMINI_25_FLASH,
    GEMINI_36_FLASH,
    GEMINI_38_FLASH,
    GEMINI_FREE_TIER,
    GEMINI_PAID_TIER,
    LLMRole,
    ModelEndpoint,
    RoleModelConfig,
)
from finesub.llm.routing.profiles import resolve_profile
from finesub.llm.rate_limit import ModelRateLimiter

GEMMA = ModelEndpoint(
    GEMINI_FREE_TIER, "gemini/gemma-4-31b-it", native_search_tool="google_search"
)
FLASH_36 = ModelEndpoint(GEMINI_FREE_TIER, GEMINI_36_FLASH)
FLASH_25 = ModelEndpoint(
    GEMINI_FREE_TIER, GEMINI_25_FLASH, native_search_tool="google_search"
)


def test_endpoint_supports_reads_each_bit_independently() -> None:
    # Splitting supports_video_audio matters here: Gemma carries a native
    # search tool but no media at all.
    assert endpoint_supports(GEMMA, needs_native_search=True)
    assert not endpoint_supports(GEMMA, needs_audio=True)
    assert not endpoint_supports(GEMMA, needs_video=True)

    assert endpoint_supports(FLASH_36, needs_audio=True, needs_video=True)
    assert not endpoint_supports(FLASH_36, needs_native_search=True)

    assert endpoint_supports(FLASH_25, needs_audio=True, needs_native_search=True)
    # A native call needs the *target's* tool too, not just the fact bit --
    # a plain paid 3.8 endpoint still must not serve native calls without
    # the tool wired.
    toolless_native_fact = ModelEndpoint(GEMINI_PAID_TIER, GEMINI_38_FLASH)
    assert not endpoint_supports(toolless_native_fact, needs_native_search=True)


def test_unknown_endpoint_is_not_tightened_without_evidence() -> None:
    unknown = ModelEndpoint(
        GEMINI_PAID_TIER,
        "gemini/not-in-the-catalog",
        native_search_tool="google_search",
    )
    assert endpoint_supports(unknown, needs_audio=True, needs_native_search=True)


def test_required_chains_track_what_each_profile_actually_attaches() -> None:
    labels = lambda profile: [c.label for c in required_chains(profile)]

    # text routes: no query round, no media chain.
    text = required_chains(resolve_profile("text", "none", "quality"))
    assert len(text) == 1
    assert not text[0].needs_audio and not text[0].needs_video

    # text-high needs the native bit on the correction requirement. Since the
    # 2026-08-12 binding fix only the paid full-Flash member can serve it --
    # its target declares the search tool; the free members are filtered out
    # because they cannot ground at all.
    native = required_chains(resolve_profile("text", "native", "quality"))[0]
    assert native.needs_native_search
    assert [endpoint.target_id for endpoint in usable_endpoints(native)] == [
        "gemini-paid-3_8-flash",
    ]

    # mm-low: harness injection is the window's own request turn -- the
    # correction chain, still no media.
    assert labels(resolve_profile("text", "local", "quality")) == ["纠错窗 (correction window)"]

    # video run: the window (request turn and delivery) reads the mp4 clip.
    high = required_chains(resolve_profile("video", "local", "quality"))
    assert len(high) == 1
    assert high[0].needs_video and high[0].needs_audio


@pytest.mark.parametrize(
    "media,retrieval,difficulty",
    [
        ("text", "none", "efficiency"),
        ("text", "none", "quality"),
        ("text", "local", "quality"),
        ("audio", "local", "quality"),
        ("video", "local", "quality"),
        # Native works on the shipped preset since the 2026-08-12 binding fix:
        # paid 3.8 declares the search tool, so the bound groups have a
        # grounding member.
        ("text", "native", "quality"),
    ],
)
def test_every_shipped_profile_has_a_usable_chain(
    media: str, retrieval: str, difficulty: str
) -> None:
    validate_profile_capabilities(resolve_profile(media, retrieval, difficulty))


def test_native_retrieval_fails_fast_without_a_native_capable_binding(
    monkeypatch,
) -> None:
    """When nothing bound can ground, startup validation errors rather than
    downgrading (plan v2 D4: no fallback chain, no silent downgrade), and the
    message points at the fix -- the packaged free-tier native group."""

    real = capabilities.endpoint_supports

    def no_grounding(endpoint, **kwargs):
        if kwargs.get("needs_native_search"):
            return False
        return real(endpoint, **kwargs)

    monkeypatch.setattr(capabilities, "endpoint_supports", no_grounding)
    with pytest.raises(CapabilityUnavailableError) as excinfo:
        validate_profile_capabilities(resolve_profile("text", "native", "quality"))
    message = str(excinfo.value)
    assert "native" in message
    assert "gemini-native-search" in message


def test_validation_fails_fast_when_a_pool_is_switched_off(monkeypatch) -> None:
    monkeypatch.setattr(api_keys, "provider_tier_enabled", lambda _tier: False)
    with pytest.raises(CapabilityUnavailableError) as excinfo:
        validate_profile_capabilities(resolve_profile("video", "local", "quality"))
    message = str(excinfo.value)
    assert "纠错窗" in message
    assert "audio" in message and "video" in message


def test_agent_only_capability_check_uses_effective_policy(
    tmp_path, monkeypatch
) -> None:
    from finesub.llm.routing.model_routes import default_model_routes

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        '[llm]\nexecution_policy = "agent-only"\npreset = "agy"\n', encoding="utf-8"
    )
    monkeypatch.setenv("FINESUB_CONFIG_FILE", str(config_path))
    app_config.clear_config_cache()
    default_model_routes.cache_clear()
    monkeypatch.setattr(api_keys, "provider_tier_enabled", lambda _tier: False)

    try:
        validate_profile_capabilities(resolve_profile("text", "none", "quality"))
        # Packaged Agy is subscription-backed and needs no API-key tier, so the
        # agy preset still has something to call once every tier is disabled --
        # its text cells reach Sonnet, its media cells the Gemini agy fronts.
        validate_profile_capabilities(resolve_profile("audio", "local", "quality"))
    finally:
        app_config.clear_config_cache()
        default_model_routes.cache_clear()


@pytest.mark.parametrize("media", ["audio", "video"])
def test_a_text_only_model_is_refused_media_and_told_the_switch(text_only_model, media) -> None:
    with pytest.raises(CapabilityUnavailableError) as excinfo:
        refuse_unmet_capabilities(resolve_profile(media, "local", "quality"))
    assert "--llm-media text" in str(excinfo.value)


def test_a_text_only_model_runs_text_without_a_warning(text_only_model, reported) -> None:
    with reporting_to(reported):
        validate_profile_capabilities(resolve_profile("text", "local", "quality"))
    assert reported.codes() == []


def test_a_model_that_hears_but_does_not_see_is_told_audio(monkeypatch) -> None:
    real = capabilities.endpoint_supports
    monkeypatch.setattr(capabilities, "endpoint_supports",
                        lambda endpoint, **needs: not needs.get("needs_video") and real(endpoint, **needs))
    with pytest.raises(CapabilityUnavailableError, match="--llm-media audio"):
        refuse_unmet_capabilities(resolve_profile("video", "local", "quality"))


def test_no_media_switch_is_suggested_when_none_would_help(monkeypatch) -> None:
    monkeypatch.setattr(api_keys, "provider_tier_enabled", lambda _tier: False)
    with pytest.raises(CapabilityUnavailableError) as excinfo:
        refuse_unmet_capabilities(resolve_profile("audio", "local", "quality"))
    assert "--llm-media" not in str(excinfo.value)


CODEX_HEARS = ModelEndpoint("local-codex", "gpt-6.3-astra", backend="local_agent")
AGY_HEARS = ModelEndpoint("local-agy", "gemini-4-helium", backend="local_agent")


@pytest.fixture
def media_logins(monkeypatch):
    """What each agent tier's driver answers about its login ("" for ready), and who was asked."""
    answers, asked = {"local-codex": "log in"}, []

    def driver(_settings, *, provider_tier, model):
        asked.append(provider_tier)
        return SimpleNamespace(media_login_command=lambda: answers.get(provider_tier, ""))

    monkeypatch.setattr(capabilities.execution_policy, "driver_for_provider_tier", driver)
    monkeypatch.setattr(capabilities, "_MEDIA_LOGIN_DONE", set())
    return SimpleNamespace(answers=answers, asked=asked)


def test_media_waits_for_a_login_only_when_every_model_does(media_logins) -> None:
    ask = capabilities.media_login_command
    assert ask([CODEX_HEARS]) == "log in"
    assert ask([CODEX_HEARS, AGY_HEARS]) == "" and ask([]) == ""
    media_logins.asked.clear()
    assert ask([CODEX_HEARS, FLASH_36]) == "" and media_logins.asked == [], "an API model needs nobody asked"


def test_a_login_made_meanwhile_is_seen_and_then_kept(media_logins) -> None:
    ask = capabilities.media_login_command
    assert ask([CODEX_HEARS]) == "log in"
    media_logins.answers["local-codex"] = ""
    assert ask([CODEX_HEARS]) == "" and ask([CODEX_HEARS]) == ""
    assert media_logins.asked == ["local-codex"] * 2


def test_test_profile_skips_the_check(monkeypatch) -> None:
    monkeypatch.setattr(api_keys, "provider_tier_enabled", lambda _tier: False)
    validate_profile_capabilities(resolve_profile("video", "local", "quality"), test_profile=True)


def test_runtime_chain_skips_endpoints_that_cannot_take_the_attachment(monkeypatch) -> None:
    """A media call must not fall back onto a text-only endpoint."""

    seen: list[str] = []

    def fake_chat_complete(messages, *, model, **kwargs):
        seen.append(model)
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    monkeypatch.setattr("finesub.llm.llm_runtime.chat_complete", fake_chat_complete)
    client = RoleClient(
        role_configs={
            LLMRole.AUDIO_MULTIMODAL: RoleModelConfig(
                role=LLMRole.AUDIO_MULTIMODAL,
                # Gemma first: it must be skipped for an audio attachment.
                endpoint_chain=(GEMMA, FLASH_36),
                test_endpoint=FLASH_36,
            )
        },
        rate_limiter=ModelRateLimiter(enabled=False),
    )
    result = client.complete(
        LLMRole.AUDIO_MULTIMODAL,
        [{"role": "user", "content": "hi"}],
        file_ref=UploadedFileRef(
            file_id="f", filename="clip.aac", mime_type="audio/aac"
        ),
    )
    assert isinstance(result, LLMCallResult)
    assert seen == [GEMINI_36_FLASH]


def test_runtime_chain_keeps_text_only_endpoints_without_an_attachment(monkeypatch) -> None:
    seen: list[str] = []

    def fake_chat_complete(messages, *, model, **kwargs):
        seen.append(model)
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    monkeypatch.setattr("finesub.llm.llm_runtime.chat_complete", fake_chat_complete)
    client = RoleClient(
        role_configs={
            LLMRole.GENERAL_CAPABLE: RoleModelConfig(
                role=LLMRole.GENERAL_CAPABLE,
                endpoint_chain=(GEMMA, FLASH_36),
                test_endpoint=FLASH_36,
            )
        },
        rate_limiter=ModelRateLimiter(enabled=False),
    )
    client.complete(
        LLMRole.GENERAL_CAPABLE,
        [{"role": "user", "content": "hi"}],
        max_tokens=32_768,
    )
    assert seen == ["gemini/gemma-4-31b-it"]


def test_chain_requirement_lists_the_bits_it_wants() -> None:
    requirement = ChainRequirement(
        label="x", endpoints=(FLASH_36,), needs_audio=True, needs_native_search=True
    )
    assert requirement.missing_capabilities() == ("audio", "native_search")


def test_switch_vectors_carry_no_calibration_notice() -> None:
    """The output coefficient is not calibrated per switch vector and says
    nothing at run time (owner 2026-09-30) -- neither for never-measured
    vectors nor for ones whose old measurement went stale. Native retrieval
    no longer warns about a forced basic prompt either: that warning died with
    the v1 native chain (plan v2 D4)."""

    from finesub.llm.routing.capabilities import profile_warnings

    for switches in (
        ("audio", "none", "quality"),
        ("text", "none", "efficiency"),
        ("video", "local", "quality"),
        ("text", "native", "quality"),
    ):
        assert profile_warnings(resolve_profile(*switches)) == [], switches


def test_the_parallel_notice_keeps_its_semantics_and_drops_the_p7d_claim() -> None:
    """P7d (calibrating the concurrency cap) was ruled out on 2026-08-30, so
    the notice no longer calls the cap uncalibrated (owner 2026-09-30); what
    parallel gives up between windows is still worth saying."""

    from finesub.llm.routing.capabilities import profile_warnings

    messages = profile_warnings(resolve_profile("audio", "local", "quality", "parallel"))
    assert len(messages) == 1
    assert "advice 台账" in messages[0]
    assert "未标定" not in messages[0] and "P7d" not in messages[0]


def _routes_binding(group_targets, catalog=None):
    """Routes whose active preset binds one correction cell to `group_targets`."""

    from finesub.llm.routing.model_routes import load_model_routes

    return load_model_routes(
        catalog=catalog,
        user_config={
            "preset": "under-test",
            "model_groups": {"under-test": {"targets": group_targets}},
            "presets": {
                "under-test": {
                    "name": "被测",
                    "test_target": "gemini-free-3_5-flash-lite",
                    "bindings": {"correction-text/quality": "under-test"},
                }
            },
        }
    )


class _WarningRecorder(NullReporter):
    def __init__(self) -> None:
        self.messages: list[str] = []

    def warning(self, code, message, *, impact="", action="") -> None:
        self.messages.append(message)


def test_the_shipped_preset_clears_the_window_gate() -> None:
    """Every reachable group of the packaged presets, silently.

    Also the ratchet that stops a future catalog edit from locking the shipped
    configuration out of its own correction stage.
    """

    recorder = _WarningRecorder()
    with reporting_to(recorder):
        capabilities.check_model_group_windows()

    assert recorder.messages == []


def test_a_model_with_a_context_window_is_judged_on_its_two_columns(
    tmp_path: Path,
) -> None:
    """192000 in, 64000 out, in a 192000 context window passes.

    The shape CodeBuddy's Hunyuan 3 row had (removed 2026-11-16), written over
    a packaged row here. Owner ruling 2026-09-03 -- the total is bounded but
    the shape is healthy. The planning envelope would say 192000 - 64000 =
    128000 and warn; the gate asks a different question and must not borrow
    that number.
    """

    from finesub.llm.routing.model_catalog import load_effective_catalog

    extra = tmp_path / "model_catalog.toml"
    extra.write_text(
        "[models.local-codebuddy-hy4flash-free]\n"
        "max_input_tokens = 192000\n"
        "max_output_tokens = 64000\n"
        "context_window = 192000\n",
        encoding="utf-8",
    )
    routes = _routes_binding(
        ["local-codebuddy-hy4flash-free"], catalog=load_effective_catalog(extra)
    )
    recorder = _WarningRecorder()

    with reporting_to(recorder):
        capabilities.check_model_group_windows(routes)

    assert recorder.messages == []
    assert routes.group_declared_minima("under-test") == (192_000, 64_000)
    assert routes.group_planning_envelope("under-test") == (128_000, 64_000)


def test_a_target_outside_every_group_is_not_inspected() -> None:
    """`gemini-free-gemma-4-31b` declares 16000 input and must not be read.

    It is the grounded-search target: it belongs to no model group and answers
    no correction window, so a gate that walked the catalog rather than the
    bound groups would refuse to run on the shipped configuration.
    """

    from finesub.llm.routing.model_routes import default_model_routes

    routes = default_model_routes()
    assert routes.target_fact("gemini-free-gemma-4-31b").max_input_tokens == 16_000
    in_a_group = {
        target_id
        for group_id in routes.reachable_group_ids()
        for target_id in routes.model_groups[group_id].target_ids
    }
    assert "gemini-free-gemma-4-31b" not in in_a_group


#: The packaged target whose catalog row the shrinking fixture rewrites.
_SHRUNK = "gemini-free-3_6-flash"


def _routes_with_member(max_input: int, max_output: int):
    """Routes whose only bound member declares these two limits.

    Shrinks an existing row rather than adding one: a catalog row only grows
    its own target when its provider kind is a custom one, so an invented
    Gemini fact would be wired to nothing.
    """

    import dataclasses

    from finesub.llm.routing.model_catalog import default_model_catalog
    from finesub.llm.routing.model_routes import load_model_routes

    rows = [
        dataclasses.replace(
            entry,
            max_input_tokens=max_input,
            max_output_tokens=max_output,
            context_window=max_input + max_output,
        )
        if entry.fact_id == _SHRUNK
        else entry
        for entry in default_model_catalog()
    ]
    return load_model_routes(
        catalog=rows,
        user_config={
            "preset": "under-test",
            "model_groups": {"under-test": {"targets": [_SHRUNK]}},
            "presets": {
                "under-test": {
                    "name": "被测",
                    "test_target": "gemini-free-3_5-flash-lite",
                    "bindings": {"correction-text/quality": "under-test"},
                }
            },
        },
    )


def test_a_small_member_warns_but_the_run_continues() -> None:
    recorder = _WarningRecorder()

    with reporting_to(recorder):
        capabilities.check_model_group_windows(_routes_with_member(100_000, 40_000))

    # One warning, however many groups the shrunken row sits in -- and it does
    # sit in several, because the default preset's groups stay reachable and
    # share their targets.
    assert len(recorder.messages) == 1
    assert "under-test" in recorder.messages[0]
    assert "100000 < 192000" in recorder.messages[0]


def test_a_member_under_the_floor_refuses_before_asr() -> None:
    """Refusing, not warning -- and from `run_pipeline`, not the LLM stage.

    Either column on its own is enough: the second case has a perfectly good
    output limit and is still refused for what it can be told.
    """

    with pytest.raises(capabilities.ModelWindowTooSmallError):
        capabilities.check_model_group_windows(_routes_with_member(194_000, 20_000))
    with pytest.raises(capabilities.ModelWindowTooSmallError):
        capabilities.check_model_group_windows(_routes_with_member(16_000, 65_536))
