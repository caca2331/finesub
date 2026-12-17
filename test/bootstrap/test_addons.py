"""On-demand add-ons beside the managed runtime (`finesub_bootstrap.addons`), and the shell's use of them."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib
from types import SimpleNamespace

import pytest

from finesub_bootstrap import addons, download_routes
from finesub_bootstrap import shell as shell_module
from finesub_bootstrap.environment import RuntimeEnvironment
from finesub_bootstrap.paths import AppPaths
from finesub_bootstrap.resources import ResourceManager
from finesub_bootstrap.shell import Shell, _fetches_a_glossary
from scripts.make_addon_lock import AddonLockError, cut
from scripts.make_cn_lock import assert_equivalent

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PACKAGED = REPOSITORY_ROOT / "src" / "finesub_bootstrap"
RUNTIME_LOCK = PACKAGED / "pylock.win-py312.toml"


def _lock_text(packages: dict[str, str]) -> str:
    return 'lock-version = "1.0"\n' + "".join(
        f'\n[[packages]]\nname = "{name}"\nversion = "{version}"\n' for name, version in packages.items())


def _addon(tmp_path: Path) -> addons.Addon:
    lock = tmp_path / "source" / "pylock.win-py312.kb-phonetic.toml"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(_lock_text({"tiny": "1.0"}), encoding="utf-8")
    return addons.Addon(id="kb-phonetic", lock=lock, download_size="1 MB", installed_size="2 MB",
                        purpose="测试用途")


def _put_distribution(target: Path, name: str = "tiny", version: str = "1.0") -> None:
    """What uv leaves in a `--target` directory: the files and a RECORD listing them."""

    content = b"X = 1\n"
    digest = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
    (target / name).mkdir(parents=True, exist_ok=True)
    (target / name / "__init__.py").write_bytes(content)
    dist_info = target / f"{name}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "RECORD").write_text(f"{name}/__init__.py,{digest},{len(content)}\n{dist_info.name}/RECORD,,\n",
                                      encoding="utf-8")


def _runtime(tmp_path: Path, run=None) -> RuntimeEnvironment:
    paths = AppPaths.for_root(tmp_path / "root", data_root=tmp_path / "data")
    uv = tmp_path / "uv.exe"
    uv.write_bytes(b"uv")
    runtime = RuntimeEnvironment(
        paths=paths,
        app_source=tmp_path / "source",
        runtime_lock=tmp_path / "source" / "pylock.win-py312.toml",
        uv_executable=lambda: uv,
        command_runner=run or (lambda command, **kwargs: subprocess.CompletedProcess(command, 0)),
        runtime_validator=lambda _python: (True, ""),
    )
    runtime.python_executable.parent.mkdir(parents=True, exist_ok=True)
    runtime.python_executable.write_bytes(b"python")
    return runtime


def _installing(calls: list[list[str]], *, fail_on=None, failure=None, put=True):
    """A uv stand-in that records each command and, unless told otherwise, installs `tiny` into `--target`."""

    def run(command, **kwargs):
        calls.append(list(command))
        if command[1:3] == ["cache", "clean"]:
            return subprocess.CompletedProcess(command, 0)
        lock = command[command.index("--requirement") + 1]
        if fail_on is not None and lock.endswith(fail_on):
            raise failure
        if put:
            _put_distribution(Path(command[command.index("--target") + 1]))
        return subprocess.CompletedProcess(command, 0)

    return run


# --- the add-on itself ------------------------------------------------------------------------------------------------


def test_install_aims_the_runtimes_install_at_a_directory_beside_it(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "global")
    calls: list[list[str]] = []
    runtime = _runtime(tmp_path, _installing(calls))
    addon = _addon(tmp_path)

    addons.install(runtime, addon)

    [command] = calls
    assert command[1:3] == ["pip", "install"]
    assert command[command.index("--python") + 1] == str(runtime.python_executable)
    assert command[command.index("--target") + 1] == str(addons.root(runtime.paths, addon).with_name("kb-phonetic.staging"))
    assert command[command.index("--requirement") + 1] == str(addon.lock)
    assert addons.state(runtime.paths, addon) == "ready"
    assert not addons.root(runtime.paths, addon).with_name("kb-phonetic.staging").exists()
    # Outside the runtime's own tree: a rebuild replaces `runtime_root` and leaves this alone.
    assert runtime.runtime_root not in addons.root(runtime.paths, addon).parents


def test_a_mirror_failure_falls_back_to_the_official_lock_like_the_runtime(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "cn")
    calls: list[list[str]] = []
    failure = subprocess.CalledProcessError(1, ["uv"], output="error: Failed to fetch: connection reset by peer")
    runtime = _runtime(tmp_path, _installing(calls, fail_on=".cn.toml", failure=failure))
    addon = _addon(tmp_path)
    addon.lock.with_name("pylock.win-py312.kb-phonetic.cn.toml").write_text(_lock_text({"tiny": "1.0"}), "utf-8")

    addons.install(runtime, addon)

    assert [Path(c[c.index("--requirement") + 1]).name for c in calls] == [
        "pylock.win-py312.kb-phonetic.cn.toml", "pylock.win-py312.kb-phonetic.toml"]
    assert download_routes.failures(runtime.paths.data_root, "pypi") == 1
    assert addons.state(runtime.paths, addon) == "ready"


def test_the_install_runs_through_the_live_proxy_route(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "global")
    from finesub_bootstrap import environment as environment_module

    monkeypatch.setattr(environment_module, "apply_network_environment",
                        lambda env: env.update(HTTPS_PROXY="http://127.0.0.1:7890"))
    seen: list[dict] = []
    calls: list[list[str]] = []
    install = _installing(calls)

    def run(command, **kwargs):
        seen.append(kwargs["env"])
        return install(command, **kwargs)

    runtime = _runtime(tmp_path, run)
    addons.install(runtime, _addon(tmp_path))

    assert seen[0]["HTTPS_PROXY"] == "http://127.0.0.1:7890"
    assert seen[0]["UV_CACHE_DIR"] == str(runtime.paths.cache / "uv")


def test_a_tree_that_does_not_match_its_lock_is_not_swapped_in(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "global")
    runtime = _runtime(tmp_path, _installing([]))
    addon = _addon(tmp_path)
    addons.install(runtime, addon)
    calls: list[list[str]] = []
    runtime.command_runner = _installing(calls, put=False)  # uv "succeeds" but nothing lands

    with pytest.raises(RuntimeError, match="仍有文件缺失"):
        addons.install(runtime, addon, force=True)

    # mended once the way the runtime is: the cache entry evicted, the package reinstalled, then given up
    assert ["cache", "clean", "tiny"] in [c[1:4] for c in calls]
    assert sum("--reinstall-package" in c for c in calls) == 1

    assert addons.state(runtime.paths, addon) == "ready"  # the old one is untouched
    assert not addons.root(runtime.paths, addon).with_name("kb-phonetic.staging").exists()


def test_states(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "global")
    runtime = _runtime(tmp_path, _installing([]))
    addon = _addon(tmp_path)
    assert addons.state(runtime.paths, addon) == "absent"

    addons.install(runtime, addon)
    assert addons.state(runtime.paths, addon) == "ready"

    # A comment or a line ending is not a different lock; a different package set is.
    addon.lock.write_bytes(("# regenerated\n" + _lock_text({"tiny": "1.0"})).replace("\n", "\r\n").encode())
    assert addons.state(runtime.paths, addon) == "ready"
    addon.lock.write_text(_lock_text({"tiny": "1.1"}), encoding="utf-8")
    assert addons.state(runtime.paths, addon) == "outdated"

    addon.lock.write_text(_lock_text({"tiny": "1.0"}), encoding="utf-8")
    (addons.root(runtime.paths, addon) / "tiny" / "__init__.py").unlink()
    assert addons.state(runtime.paths, addon) == "damaged"


def test_a_lost_marker_is_damaged_not_absent(tmp_path: Path, monkeypatch) -> None:
    """Absent would never be mended; a directory that is there was installed once (it is only swapped in whole)."""

    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "global")
    runtime = _runtime(tmp_path, _installing([]))
    addon = _addon(tmp_path)
    addons.install(runtime, addon)
    (addons.root(runtime.paths, addon) / addons.MARKER).unlink()
    assert addons.state(runtime.paths, addon) == "damaged"


def test_an_addon_another_process_made_ready_is_not_installed_again(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "global")
    calls: list[list[str]] = []
    runtime = _runtime(tmp_path, _installing(calls))
    addon = _addon(tmp_path)
    assert addons.install(runtime, addon) is True
    calls.clear()

    assert addons.install(runtime, addon) is False  # checked again inside the install lock
    assert calls == []
    assert addons.install(runtime, addon, force=True) is True
    assert calls


def test_a_cache_that_handed_back_a_broken_tree_is_mended_once(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "global")
    calls: list[list[str]] = []
    first = _installing(calls, put=False)
    then = _installing(calls)
    runtime = _runtime(tmp_path, lambda command, **kwargs: (
        then if any("--reinstall-package" in c for c in calls + [list(command)]) else first)(command, **kwargs))
    addon = _addon(tmp_path)

    addons.install(runtime, addon)

    assert ["cache", "clean", "tiny"] in [c[1:4] for c in calls]
    assert addons.state(runtime.paths, addon) == "ready"


@pytest.mark.parametrize("failing", ["aside", "in"])
def test_a_failed_swap_keeps_the_old_addon(tmp_path: Path, monkeypatch, failing) -> None:
    """Moving the old one aside fails whole on Windows while a worker has its modules loaded; a failed swap-in puts
    the old one back. Either way it is still `ready` and no staging is left."""

    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "global")
    runtime = _runtime(tmp_path, _installing([]))
    addon = _addon(tmp_path)
    addons.install(runtime, addon)
    directory = addons.root(runtime.paths, addon)
    real = addons.replace_path

    def replace(source, destination, **kwargs):
        if (failing == "aside" and Path(source) == directory) or (
                failing == "in" and Path(destination) == directory and Path(source).name.endswith(".staging")):
            raise PermissionError("in use")
        return real(source, destination, **kwargs)

    monkeypatch.setattr(addons, "replace_path", replace)
    with pytest.raises(PermissionError):
        addons.install(runtime, addon, force=True)

    assert addons.state(runtime.paths, addon) == "ready"
    assert not directory.with_name("kb-phonetic.staging").exists()


# --- the shell --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "fetches"),
    [(["glossary", "fetch", "原神"], True), (["--root", "kb", "glossary", "fetch", "genshin"], True),
     (["--root=kb", "glossary", "fetch", "原神"], True),
     (["show", "glossary"], False), (["glossary"], False), ([], False),
     (["glossary", "fetch", "--help"], False), (["glossary", "fetch", "-h"], False),
     (["ack", "glossary", "fetch"], False)],
)
def test_which_command_lines_fetch_a_glossary(arguments, fetches) -> None:
    assert _fetches_a_glossary(arguments) is fetches


def _shell(tmp_path: Path, monkeypatch, *, status: int = 0, development: bool = False):
    """A shell whose runtime launch ends in ``status`` and whose add-on install is recorded."""

    paths = AppPaths.for_root(tmp_path / "root")
    runtime = RuntimeEnvironment(
        paths=paths,
        app_source=tmp_path / "source",
        runtime_lock=tmp_path / "source" / "pylock.win-py312.toml",
        uv_executable=lambda: tmp_path / "uv.exe",
        development_python=Path("python.exe") if development else None,
    )
    shell = Shell(paths=paths, resources=ResourceManager(paths, []), runtime=runtime)
    shell.ensure_ready = lambda **_kwargs: True
    shell._ensure_capabilities = lambda _arguments: None
    shell._prefer_capabilities = lambda _arguments: None
    shell.tool_directory = lambda *_names: None
    shell.tool_file = lambda *_names: None
    shell._git_path_dirs = lambda: []
    shell._yt_dlp_python_path = lambda: []
    contexts: list[dict] = []

    def worker_context(**kwargs):
        contexts.append(kwargs)
        return SimpleNamespace(python_executable=Path("python.exe"), environment={})

    runtime.worker_context = worker_context

    class Child:
        def __init__(self, argv, env):
            pass

        def wait(self):
            return status

    monkeypatch.setattr(shell_module.subprocess, "Popen", Child)
    addon = _addon(tmp_path)
    monkeypatch.setattr(addons, "KB_PHONETIC", addon)
    monkeypatch.setattr(addons, "ADDONS", (addon,))
    installs: list[str] = []
    monkeypatch.setattr(addons, "install", lambda _runtime, which, **_kw: installs.append(which.id))
    return shell, installs, contexts


@pytest.mark.parametrize(
    ("arguments", "status", "development", "installed"),
    [
        (["glossary", "fetch", "原神"], 0, False, ["kb-phonetic"]),
        (["glossary", "fetch", "原神"], 1, False, []),  # the glossary did not install: nor does the add-on
        (["show", "某条目"], 0, False, []),
        (["glossary", "fetch", "原神"], 0, True, []),  # a checkout: the developer's own `pip install`
    ],
)
def test_a_glossary_fetch_installs_the_reading_library(
    tmp_path: Path, monkeypatch, capsys, arguments, status, development, installed
) -> None:
    shell, installs, _contexts = _shell(tmp_path, monkeypatch, status=status, development=development)

    assert shell.run_in_runtime(shell_module.KNOWLEDGE_MODULE, arguments) == status
    assert installs == installed
    err = capsys.readouterr().err
    # Said before it downloads: what for, how big, that it happens once.
    assert ("测试用途要读音库 kb-phonetic（下载1 MB，装好2 MB，只装一次" in err) is bool(installed)


def test_a_failed_install_is_a_warning_not_the_commands_failure(tmp_path: Path, monkeypatch, capsys) -> None:
    shell, _installs, _contexts = _shell(tmp_path, monkeypatch)

    def offline(_runtime, _addon, **_kwargs):
        raise subprocess.CalledProcessError(1, ["uv"], output="error: Failed to fetch: dns error")

    monkeypatch.setattr(addons, "install", offline)

    assert shell.run_in_runtime(shell_module.KNOWLEDGE_MODULE, ["glossary", "fetch", "原神"]) == 0
    err = capsys.readouterr().err
    assert "正在安装" in err and "Warning: 读音库 kb-phonetic 没装上" in err
    assert "glossary fetch" in err  # the way to try again


def test_only_a_ready_addon_reaches_the_worker(tmp_path: Path, monkeypatch) -> None:
    shell, _installs, contexts = _shell(tmp_path, monkeypatch)
    monkeypatch.setattr(addons, "state", lambda _paths, _addon: "absent")
    shell.run_in_runtime(shell_module.KNOWLEDGE_MODULE, ["show", "x"])
    monkeypatch.setattr(addons, "state", lambda _paths, _addon: "ready")
    shell.run_in_runtime(shell_module.KNOWLEDGE_MODULE, ["show", "x"])

    root = addons.root(shell.paths, addons.KB_PHONETIC)
    assert root not in contexts[0]["extra_python_path"]
    assert root in contexts[1]["extra_python_path"]


def test_a_glossary_fetch_mends_its_addon_once_after_the_fetch(tmp_path: Path, monkeypatch) -> None:
    shell, installs, contexts = _shell(tmp_path, monkeypatch)
    monkeypatch.setattr(addons, "state", lambda _paths, _addon: "outdated")

    shell.run_in_runtime(shell_module.KNOWLEDGE_MODULE, ["glossary", "fetch", "原神"])

    assert installs == ["kb-phonetic"]  # not once before the fetch and again after it


@pytest.mark.parametrize(("auto_repair", "reinstalled"), [(True, ["kb-phonetic"]), (False, [])])
def test_an_outdated_addon_is_reinstalled_under_auto_repair(
    tmp_path: Path, monkeypatch, capsys, auto_repair, reinstalled
) -> None:
    from finesub_bootstrap import runtime_health

    shell, installs, contexts = _shell(tmp_path, monkeypatch)
    shell._runtime_settings_cache = runtime_health.RuntimeSettings(auto_repair=auto_repair)
    monkeypatch.setattr(addons, "state", lambda _paths, _addon: "outdated")

    shell.run_in_runtime(shell_module.KNOWLEDGE_MODULE, ["show", "x"])

    assert installs == reinstalled
    # reinstalled, it serves this very run; left outdated, it stays off the path
    assert (addons.root(shell.paths, addons.KB_PHONETIC) in contexts[0]["extra_python_path"]) is auto_repair
    if not auto_repair:
        assert "auto_repair = false" in capsys.readouterr().err


# --- the shipped locks ------------------------------------------------------------------------------------------------


def _packages(lock: Path) -> dict[str, str]:
    return {p["name"]: str(p["version"]) for p in tomllib.loads(lock.read_text(encoding="utf-8"))["packages"]}


def test_the_shipped_addon_lock_adds_only_what_the_runtime_lacks() -> None:
    """PYTHONPATH sits ahead of site-packages: a runtime package in the add-on would shadow the runtime's copy."""

    runtime, addon = _packages(RUNTIME_LOCK), _packages(addons.KB_PHONETIC.lock)
    assert addon and not set(addon) & set(runtime)


def test_the_kb_phonetic_extra_is_covered_by_the_two_locks() -> None:
    """An extra that grew without regenerating the add-on lock would install without its new package."""

    import re

    project = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wanted = {re.split(r"[<>=!~\[ ;]", requirement, maxsplit=1)[0].lower()
              for requirement in project["project"]["optional-dependencies"]["kb-phonetic"]}
    assert wanted <= set(_packages(RUNTIME_LOCK)) | set(_packages(addons.KB_PHONETIC.lock))


def test_the_shipped_regional_addon_lock_is_the_same_files_elsewhere() -> None:
    regional = addons.KB_PHONETIC.lock.with_name("pylock.win-py312.kb-phonetic.cn.toml")
    assert_equivalent(addons.KB_PHONETIC.lock, regional)
    assert "files.pythonhosted.org" not in regional.read_text(encoding="utf-8")


def test_the_cut_refuses_a_resolve_that_moved_runtime_packages() -> None:
    base = _lock_text({"numpy": "2.0"})
    assert '"rapidfuzz"' in cut(_lock_text({"numpy": "2.0", "rapidfuzz": "3.0"}), base, extra="kb-phonetic")
    with pytest.raises(AddonLockError, match="moved"):
        cut(_lock_text({"numpy": "2.1", "rapidfuzz": "3.0"}), base, extra="kb-phonetic")
    with pytest.raises(AddonLockError, match="lacks"):
        cut(_lock_text({"rapidfuzz": "3.0"}), base, extra="kb-phonetic")


def test_the_marker_names_the_lock_it_came_from(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FINESUB_DOWNLOAD_REGION", "global")
    runtime = _runtime(tmp_path, _installing([]))
    addon = _addon(tmp_path)
    addons.install(runtime, addon)
    marker = json.loads((addons.root(runtime.paths, addon) / addons.MARKER).read_text(encoding="utf-8"))
    assert marker["addon"] == "kb-phonetic" and len(marker["lockHash"]) == 64
