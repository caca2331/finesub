"""Usage telemetry's switch, outbox, sending and command (`finesub.telemetry`).

The collectors that read a finished task are `test_telemetry_collect.py`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import httpx
import pytest

from finesub import config, reporting
from finesub import telemetry
from finesub.telemetry import __main__ as command
from finesub.telemetry import outbox, switch, upload


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A telemetry directory of its own, an empty config, and none of the switches that silence it."""

    root = tmp_path / "telemetry"
    monkeypatch.setenv("FINESUB_TELEMETRY_DIR", str(root))
    empty = tmp_path / "config.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("FINESUB_CONFIG_FILE", str(empty))
    for name in ("FINESUB_NO_TELEMETRY", "DO_NOT_TRACK", "CI"):
        monkeypatch.delenv(name, raising=False)
    # pytest sets PYTEST_CURRENT_TEST again for each phase, so it cannot be unset from here.
    monkeypatch.setattr(switch, "silenced_by", lambda: "")
    config.clear_config_cache()
    yield root
    config.clear_config_cache()


def _write_config(home: Path, text: str) -> None:
    (home.parent / "config.toml").write_text(text, encoding="utf-8")
    config.clear_config_cache()


# ----------------------------------------------------------------- the switch


def test_on_by_default(home: Path) -> None:
    assert switch.decide() == switch.Decision(True, "default")


def test_precedence_is_environment_then_config_then_command_then_default(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = switch.State.load(home)
    state.choice = "off"
    state.save()
    assert switch.decide() == switch.Decision(False, "telemetry off")

    _write_config(home, "[telemetry]\nenabled = true\n")
    assert switch.decide() == switch.Decision(True, "config.toml")

    monkeypatch.setenv("DO_NOT_TRACK", "1")
    assert switch.decide() == switch.Decision(False, "DO_NOT_TRACK")
    monkeypatch.setenv("DO_NOT_TRACK", "0")
    assert switch.decide().source == "config.toml"


_REAL_SILENCED_BY = switch.silenced_by


def test_ci_and_pytest_silence_an_enabled_switch(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(switch, "silenced_by", _REAL_SILENCED_BY)
    monkeypatch.setenv("CI", "true")
    decision = switch.decide()
    assert decision.enabled and decision.silenced == "CI" and not decision.active
    monkeypatch.setenv("CI", "false")
    assert switch.decide().silenced == "pytest"  # this very test


def test_a_corrupt_state_file_starts_over_and_never_overrides_an_off_setting(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home.mkdir(parents=True)
    (home / switch.STATE_NAME).write_text("{not json", encoding="utf-8")
    state = switch.State.load(home)
    assert state.install_id == "" and state.choice == ""
    monkeypatch.setenv("FINESUB_NO_TELEMETRY", "1")
    assert switch.decide(state).enabled is False


def test_a_broken_config_does_not_crash_the_status(home: Path) -> None:
    _write_config(home, "[telemetry\n")
    assert switch.decide().source == "default"
    assert "config.toml unreadable" in switch.config_problem()


# ----------------------------------------------------------------- the outbox


def _record(**extra) -> dict:
    return {"record_id": extra.pop("record_id", "r1"), "schema": 1, **extra}


def test_outbox_prunes_by_age_and_count(home: Path) -> None:
    now = datetime(2026, 12, 14, tzinfo=timezone.utc)
    outbox.put(home, _record(record_id="old"), now=now - timedelta(days=31))
    for index in range(outbox.MAX_RECORDS + 2):
        outbox.put(home, _record(record_id=f"r{index:03d}"), now=now - timedelta(seconds=index))
    removed = outbox.prune(home, now=now)
    names = [path.name for path in outbox.pending(home)]
    assert removed == 3
    assert len(names) == outbox.MAX_RECORDS
    assert not any("old" in name for name in names)
    assert not any(name.endswith("r201.json") for name in names)  # the oldest of the rest went


def test_an_unreadable_record_is_dropped(home: Path) -> None:
    path = outbox.put(home, _record())
    path.write_text("garbage", encoding="utf-8")
    assert outbox.load(path) is None
    assert outbox.pending(home) == []


# ----------------------------------------------------------------- sending


def test_fit_trims_calls_from_the_end_instead_of_dropping_the_record() -> None:
    calls = [{"stage": "correction", "pad": "x" * 1000} for _ in range(100)]
    body = upload.fit({"record_id": "r", "llm": {"calls": calls}}, limit=20_000)
    record = json.loads(body)
    assert len(body) <= 20_000
    assert 0 < len(record["llm"]["calls"]) < 100
    assert record["llm"]["calls_truncated"] == 100 - len(record["llm"]["calls"])
    assert upload.fit({"record_id": "r", "blob": "x" * 30_000}, limit=20_000) is None


def _serve(monkeypatch: pytest.MonkeyPatch, answer) -> list[list[str]]:
    seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ids = [record["record_id"] for record in json.loads(request.content)["records"]]
        seen.append(ids)
        return httpx.Response(answer(ids))

    monkeypatch.setattr(
        upload, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    )
    return seen


def test_sent_records_leave_the_outbox_in_batches(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for index in range(upload.MAX_BATCH_RECORDS + 5):
        outbox.put(home, _record(record_id=f"r{index:02d}"))
    seen = _serve(monkeypatch, lambda ids: 200)
    result = upload.send_pending(home)
    assert (result.sent, result.kept, result.error) == (upload.MAX_BATCH_RECORDS + 5, 0, "")
    assert [len(batch) for batch in seen] == [upload.MAX_BATCH_RECORDS, 5]


def test_a_refused_record_does_not_block_the_others(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("good1", "bad", "good2"):
        outbox.put(home, _record(record_id=name))
    _serve(monkeypatch, lambda ids: 400 if "bad" in ids else 200)
    result = upload.send_pending(home)
    assert (result.sent, result.dropped, result.kept) == (2, 1, 0)


def test_trying_records_alone_stops_when_the_server_says_slow_down(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("bad", "good1", "good2"):
        outbox.put(home, _record(record_id=name))
    answers = iter([400, 400, 429])
    seen = _serve(monkeypatch, lambda ids: next(answers))
    result = upload.send_pending(home)
    assert (result.dropped, result.kept, result.error, len(seen)) == (1, 2, "HTTP 429", 3)


def test_a_record_too_large_even_without_its_calls_is_dropped_and_the_rest_go(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outbox.put(home, _record(record_id="huge", pad="x" * (upload.MAX_BODY_BYTES + 1)))
    outbox.put(home, _record(record_id="fine"))
    seen = _serve(monkeypatch, lambda ids: 200)
    result = upload.send_pending(home)
    assert (result.sent, result.dropped, result.kept) == (1, 1, 0)
    assert seen == [["fine"]]


@pytest.mark.parametrize("status", [403, 404, 407])
def test_a_refusal_from_something_other_than_the_collector_keeps_the_records(
    home: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    outbox.put(home, _record())
    _serve(monkeypatch, lambda ids: status)
    result = upload.send_pending(home)
    assert (result.sent, result.dropped, result.kept) == (0, 0, 1)


def test_the_background_sender_waits_out_the_rate_limit(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for index in range(upload.MAX_BATCH_RECORDS * 2):
        outbox.put(home, _record(record_id=f"r{index}"))
    answers = iter([200, 429, 200])
    _serve(monkeypatch, lambda ids: next(answers))
    pauses: list[float] = []
    monkeypatch.setattr(upload.time, "sleep", pauses.append)
    result = upload.send_pending(home, wait_when_busy=True)
    assert (result.sent, result.kept, pauses) == (upload.MAX_BATCH_RECORDS * 2, 0, [upload.BUSY_PAUSE_SECONDS])


def test_a_manual_send_leaves_the_rest_after_a_429(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for index in range(upload.MAX_BATCH_RECORDS * 2):
        outbox.put(home, _record(record_id=f"r{index}"))
    answers = iter([200, 429])
    _serve(monkeypatch, lambda ids: next(answers))
    result = upload.send_pending(home)
    assert (result.sent, result.kept, result.error) == (upload.MAX_BATCH_RECORDS, upload.MAX_BATCH_RECORDS, "HTTP 429")


def test_a_server_error_keeps_everything_for_later(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outbox.put(home, _record())
    _serve(monkeypatch, lambda ids: 503)
    result = upload.send_pending(home)
    assert (result.sent, result.kept, result.error) == (0, 1, "HTTP 503")


def test_a_network_failure_is_silent(home: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    outbox.put(home, _record())

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("blocked", request=request)

    monkeypatch.setattr(upload, "_client", lambda: httpx.Client(transport=httpx.MockTransport(refuse)))
    result = upload.send_pending(home)
    assert result.kept == 1 and result.error == "ConnectError"
    assert capsys.readouterr().err == ""


def test_the_endpoint_unfolds_to_a_https_address() -> None:
    assert upload.endpoint().startswith("https://") and upload.endpoint().endswith("/v1/records")


# ----------------------------------------------------------------- a run


def test_a_run_writes_one_record_per_source_and_says_so_once(home: Path, capsys) -> None:
    run = telemetry.begin("transcribe")
    assert run.active
    run.add_source({"outcome": {"status": "done"}, "empty": {}, "none": None})
    run.add_source({"outcome": {"status": "failed"}})
    files = outbox.pending(home)
    assert len(files) == 2
    record = outbox.load(files[0])
    assert record["entry"] == "transcribe" and record["schema"] == telemetry.SCHEMA_VERSION
    assert "empty" not in record and "none" not in record
    assert record["install"]["python"]
    assert capsys.readouterr().err.count("finesub telemetry off") == 1
    # The same install id on both, and on the next run.
    ids = {outbox.load(path)["install_id"] for path in files}
    assert len(ids) == 1 and ids == {switch.State.load(home).install_id}


def test_the_first_run_does_not_send_and_later_runs_send_once_a_day(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[Path] = []
    monkeypatch.setattr(upload, "send_pending", lambda root, **_: sent.append(root))
    telemetry.begin("transcribe").finish()  # nothing waiting yet
    assert sent == []
    outbox.put(home, _record())
    telemetry.begin("transcribe").finish()
    telemetry.begin("transcribe").finish()  # same day: no second send
    assert sent == [home]


def test_nothing_is_written_when_it_is_off(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINESUB_NO_TELEMETRY", "1")
    run = telemetry.begin("transcribe")
    run.add_source({"outcome": {"status": "done"}})
    assert not run.active and outbox.pending(home) == []


def test_pytest_itself_never_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINESUB_TELEMETRY_DIR", str(tmp_path))
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "this test")
    run = telemetry.begin("transcribe")
    run.add_source({"outcome": {"status": "done"}})
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------- the command


def test_off_deletes_what_is_waiting_and_status_says_why(home: Path, capsys) -> None:
    outbox.put(home, _record())
    assert command.main(["off"]) == 0
    assert outbox.pending(home) == []
    assert command.main(["status", "--one-line"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == "off (telemetry off)"


@pytest.mark.parametrize("verb", ["off", "reset-id"])
def test_a_state_that_cannot_be_written_is_reported_not_claimed(
    home: Path, capsys, monkeypatch: pytest.MonkeyPatch, verb: str
) -> None:
    outbox.put(home, _record())
    monkeypatch.setattr(switch, "write_json_atomic", lambda path, body: False)
    assert command.main([verb]) == 1
    captured = capsys.readouterr()
    assert "FINESUB_NO_TELEMETRY=1" in captured.err and captured.out == ""
    assert len(outbox.pending(home)) == 1


def test_on_says_which_setting_still_keeps_it_off(home: Path, capsys) -> None:
    _write_config(home, "[telemetry]\nenabled = false\n")
    assert command.main(["on"]) == 1
    assert "config.toml keeps telemetry off" in capsys.readouterr().err


def test_show_prints_the_records_exactly(home: Path, capsys) -> None:
    outbox.put(home, _record(model="m"))
    assert command.main(["show"]) == 0
    assert json.loads(capsys.readouterr().out) == _record(model="m")


def test_reset_id_unlinks_this_install(home: Path) -> None:
    state = switch.State.load(home)
    old = state.ensure_install_id()
    state.save()
    outbox.put(home, _record())
    assert command.main(["reset-id"]) == 0
    assert switch.State.load(home).install_id not in ("", old)
    assert outbox.pending(home) == []


# ----------------------------------------------------------------- warning codes


def test_a_warning_is_counted_once_however_many_reporters_show_it() -> None:
    import io

    before = reporting.warning_tally().get("tally-probe", 0)
    file_reporter = reporting.FileReporter(io.StringIO())
    fan = reporting.FanOutReporter(reporting.NullReporter(), file_reporter)
    with reporting.reporting_to(fan):
        reporting.current_reporter().warning("tally-probe", "message text is never counted")
    reporting.NullReporter().warning("tally-probe", "unbound")
    assert reporting.warning_tally()["tally-probe"] == before + 2


def test_a_stage_that_measured_its_peaks_writes_them_to_the_sidecar(tmp_path: Path) -> None:
    """`print_peak_resource_usage` leaves the peaks for this thread; the stage's sidecar line takes them once."""

    from finesub import stages
    from finesub.speech.runtime import resource_usage

    resource_usage._last_peaks.value = {"peak_ram_bytes": 3 << 30, "peak_gpu_bytes": 5 << 29}
    assert stages._stage_peaks() == {"peak_ram_gib": 3.0, "peak_gpu_gib": 2.5}
    assert stages._stage_peaks() == {}


class _Begun(Exception):
    pass


def _refuse_to_begin(monkeypatch: pytest.MonkeyPatch) -> None:
    import finesub.telemetry as telemetry

    def begin(entry: str):
        raise _Begun(entry)

    monkeypatch.setattr(telemetry, "begin", begin)


def test_a_correction_plan_is_not_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`correction_translation` without `--execute` only plans: telemetry is never started for it."""

    import sys as _sys

    from finesub.llm import correction_translation

    stable = tmp_path / "x-stable.json"
    stable.write_text(json.dumps({"segments": []}), encoding="utf-8")

    def stop(request):
        raise correction_translation.CorrectionRequestError("stub")

    monkeypatch.setattr(correction_translation, "run_correction_task", stop)
    _refuse_to_begin(monkeypatch)
    monkeypatch.setattr(_sys, "argv", ["prog", str(stable)])
    assert correction_translation.main() == 2
    monkeypatch.setattr(_sys, "argv", ["prog", str(stable), "--execute"])
    with pytest.raises(_Begun):
        correction_translation.main()


def test_a_reference_ingest_dry_run_is_not_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys as _sys

    from finesub.workflows import reference_ingest

    refined = tmp_path / "refined.srt"
    refined.write_text("1\n00:00:00,000 --> 00:00:01,000\n你好\n", encoding="utf-8")
    _refuse_to_begin(monkeypatch)
    monkeypatch.setitem(_sys.modules, "yt_dlp", None)
    monkeypatch.setattr(_sys, "argv", ["reference_ingest", "--task", f"{refined}|https://example.com/v", "--dry-run"])
    assert reference_ingest.main() == 0


def test_an_entry_point_record_ships_no_name_and_a_batch_shares_its_id(home: Path) -> None:
    """`record.pipeline_source` on an item whose source, audio and artifacts are all named after a person,
    and two items of one batch: two records, one batch id, none of the names."""

    from types import SimpleNamespace

    from finesub import telemetry
    from finesub.telemetry.record import FACTS_KEY, item_facts, pipeline_source

    task = home.parent / "Alice Holiday"
    task.mkdir(parents=True)
    paths = SimpleNamespace(**{name: task / f"Alice.{name}" for name in
                               ("task_artifact_dir", "metadata_json", "raw_srt", "final_srt", "stable_json")})
    run = telemetry.Run(entry="transcribe", active=True, root=home)
    for label in ("one", "two"):
        payload = {FACTS_KEY: item_facts(paths, target_stage="raw-srt", audio=task / "Alice.Bob")}
        result = SimpleNamespace(label=label, status="failed", dropped=False, failed_stage="asr",
                                 error="RuntimeError: Alice's file", error_type="RuntimeError",
                                 error_module="builtins", payload=payload)
        row = {"source": "https://www.bilibili.com/video/BV1Alice"}
        run.report(lambda result=result, row=row: pipeline_source(result, row, since=run.started), batch_size=2)
    records = [outbox.load(path) for path in outbox.pending(home)]
    assert len(records) == 2 and records[0]["batch"]["id"] == records[1]["batch"]["id"]
    assert records[0]["input"] == {"kind": "url", "site": "bilibili", "container": "other"}
    assert records[0]["outcome"]["error"] == "RuntimeError"
    dumped = json.dumps(records, ensure_ascii=False)
    for name in ("Alice", "Bob", "BV1"):
        assert name not in dumped



def test_a_run_that_failed_before_its_metadata_leaves_no_sidecar(home: Path) -> None:
    """Counting runs writes into `<stem>-metadata.json`; the record must not create it (nor its folder)
    for a run that never got that far."""

    from datetime import datetime, timezone
    from types import SimpleNamespace

    from finesub.telemetry.record import FACTS_KEY, item_facts, pipeline_source

    task = home.parent / "never-made"
    paths = SimpleNamespace(**{name: task / name for name in
                               ("task_artifact_dir", "metadata_json", "raw_srt", "final_srt", "stable_json")})
    payload = {FACTS_KEY: item_facts(paths, target_stage="raw-srt", audio=home / "a.wav")}
    result = SimpleNamespace(label="a", status="failed", dropped=False, failed_stage="asr", error="x",
                             error_type="RuntimeError", error_module="builtins", payload=payload)
    record = pipeline_source(result, {}, since=datetime.now(timezone.utc))
    assert "run_count" not in record["outcome"] and not task.exists()

def test_options_ship_their_names_and_only_closed_values() -> None:
    from finesub.telemetry.record import item_facts, options_summary

    summary = options_summary({
        "word": True, "postprocess_profile": 1, "speaker_tracks": "srt", "gpu_tier": "standard",
        "model_name": "C:/Users/Alice/models/large", "extra_info": "Alice's channel", "style": "AliceStyle",
        "speaker_tracks_note": "srt", "llm_output_scale": float("nan"), "task_id": 42,
    })
    assert summary["set"] == sorted(["word", "postprocess_profile", "speaker_tracks", "gpu_tier", "model_name",
                                     "extra_info", "style", "speaker_tracks_note", "llm_output_scale", "task_id"])
    assert summary["values"] == {"word": True, "postprocess_profile": 1, "speaker_tracks": "srt", "gpu_tier": "standard"}
    assert "Alice" not in json.dumps(summary)

    def no_paths():
        raise KeyError("audio_path")

    facts = item_facts(no_paths, target_stage="final-srt", audio="", options={"word": True})
    assert facts == {"target_stage": "final-srt"}


def test_a_report_that_cannot_be_built_is_skipped(home: Path) -> None:
    from finesub import telemetry

    def broken():
        raise PermissionError("denied")

    run = telemetry.Run(entry="transcribe", active=True, root=home)
    run.report(broken)
    assert outbox.pending(home) == []


def test_a_malformed_install_id_is_replaced(home: Path) -> None:
    state = switch.State.load(home)
    state.install_id = "alice"
    assert len(state.ensure_install_id()) == 32 and state.install_id != "alice"


def test_the_installed_clis_runtime_reports_the_shells_version(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata

    from finesub.telemetry import machine
    from finesub_bootstrap.paths import SHELL_VERSION_ENV

    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    monkeypatch.setenv(SHELL_VERSION_ENV, "0.9.1")
    assert machine.finesub_version() == "0.9.1"


def test_install_facts_need_no_pydantic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plain `[asr]` source installs have no pydantic, which `finesub_bootstrap.environment` imports."""
    import importlib
    import importlib.metadata
    import sys

    from finesub import paths
    from finesub_bootstrap.paths import SHELL_VERSION_ENV

    monkeypatch.setitem(sys.modules, "pydantic", None)
    for name in ("finesub_bootstrap.environment", "finesub_bootstrap.models", "finesub.telemetry.machine"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    machine = importlib.import_module("finesub.telemetry.machine")

    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    monkeypatch.setattr(paths, "own_checkout_root", lambda: None)
    monkeypatch.setattr(paths, "_packaged_paths", lambda: None)
    monkeypatch.setenv(SHELL_VERSION_ENV, "0.9.1")
    assert machine.finesub_version() == "0.9.1"
    assert machine.install_kind() == "cli"


@pytest.mark.parametrize(("text", "expected"), [
    ('[api]\nproxy = "socks5://127.0.0.1:1080"\n', {"used": True, "source": "config", "scheme": "socks"}),
    ('[api]\nproxy = "direct"\n', {"used": False, "source": "direct"}),
    ("[api\nproxy = ", None),
])
def test_network_facts_tell_a_socks_proxy_from_a_broken_config(
    home: Path, monkeypatch: pytest.MonkeyPatch, text: str, expected
) -> None:
    from finesub import telemetry

    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(name, raising=False)
    _write_config(home, text)
    proxy = telemetry.network_facts()["proxy"]
    if expected is None:
        assert proxy.get("source") != "config"
    else:
        assert proxy == expected


def test_fold_packs_the_endpoint_it_unpacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(upload.ENDPOINT_VARIABLE, raising=False)
    assert upload.fold(upload.endpoint()) == upload._PACKED_ENDPOINT


def test_the_knowledge_base_ships_as_a_size_tier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Top-level subjects of the default knowledge base, counted read-only; a removed one is not counted."""

    from finesub.llm.knowledge.node.store import KnowledgeStore
    from finesub.telemetry import record
    from finesub.telemetry.deid import size_tier

    root = tmp_path / "knowledge"
    root.mkdir()
    with KnowledgeStore(root / "knowledge.sqlite") as store:
        with store.begin("import") as txn:
            for index in range(10):
                txn.create_node(f"s{index}", "subject", {"surface": f"Alice{index}", "intro": "", "category": "common"})
            txn.create_node("t", "term", {"surface": "x", "desc": "d"})
            txn.create_membership("m", "s0", "t", "角色", 0)
        rev = store.current_rev()
    monkeypatch.setenv("FINESUB_KNOWLEDGE_ROOT", str(root))
    assert record._knowledge_entries() == "10-50"  # ten subjects; the term under s0 is not top-level
    with KnowledgeStore(root / "knowledge.sqlite") as store:
        with store.begin("harness") as txn:
            txn.tombstone_node("s9", expected_from_rev=rev)
    assert record._knowledge_entries() == size_tier(9, record.KB_ENTRY_EDGES) != "10-50"
    monkeypatch.setenv("FINESUB_KNOWLEDGE_ROOT", str(tmp_path / "none"))
    assert record._knowledge_entries() == ""


def test_llm_model_and_preset_overrides_ship_without_their_names() -> None:
    from finesub.llm.routing import model_routes
    from finesub.telemetry import record

    try:
        # A key outside the task groups (a typo, a name) is checked only when routes load: it ships as `other`.
        model_routes.install_runtime_preferred({"correction-mm": "Alice-private-model", "default": "m",
                                                "alice_typo": "m", "Alice_2": "m"})
        model_routes.install_runtime_preset("alice-preset")
        assert record._llm_overrides() == {"model_groups": ["correction-mm", "default", "other"],
                                           "preset_from_cli": True}
    finally:
        model_routes.install_runtime_preferred(None)
        model_routes.install_runtime_preset(None)
    assert record._llm_overrides() == {}
