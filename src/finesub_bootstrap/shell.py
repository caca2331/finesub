"""The `finesub` command line, behind the published CLI wheel.

The wheel provisions its own managed root and hands the pipeline its
environment -- knowledge base, `.env`, model caches, limiter state -- so that
logic lives here, with the caller supplying only where the pieces come from
when it builds a `Shell`. (The desktop package used to embed this class as its
own command line; it left in 0.5.0, and the seams it needed -- a shell that
cannot provision, a second front end's help -- left with it.)

Everything that is not a shell subcommand is forwarded to the pipeline inside
the managed runtime, with exactly one exception: a run that names no output
gets one, under `tasks`, so that it is filed in the shared task index and a
rerun of the same source can continue where the last one stopped. A run that
*does* name an output is passed through untouched and happens there.

That one exception is the whole budget -- and it only ever adds `-o`, never
rewrites one. The shell has no opinion about any other flag and must not grow
one: knowing which of the pipeline's forty-odd options take a value is a table
that goes stale silently.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import difflib
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from finesub_bootstrap import addons, artifacts, task_index, task_output
from finesub_bootstrap.capabilities import (
    _run_properties,
    capabilities_from_arguments,
    preferred_capabilities_from_arguments,
)
from finesub_bootstrap.environment import (
    RuntimeEnvironment,
    RuntimeInUse,
    shared_environment_overrides,
    token_counter_overrides,
)
from finesub_bootstrap.agy_records import remove_project_records_under
from finesub_bootstrap.fsops import (
    RECORD_REPLACE,
    move_store,
    remove_tree,
    replace_path,
)
from finesub_bootstrap.locks import (
    LockUnavailable,
    active_run_count,
    activity_is_idle,
    active_lock_path,
    describe_lease,
    held_task_leases,
    holding_activity,
    holding_activity_barrier,
    holding_lock,
    lease_record,
    task_lock_path,
    task_workspace_lock_path,
    try_lock,
)
from finesub_bootstrap import runtime_health, secrets
from finesub_bootstrap.migrations import apply_pending
from finesub_bootstrap.run_options import RUN_OPTIONS
from finesub_bootstrap.processes import no_window
from finesub_bootstrap.paths import (
    BIG_DATA_NAMES,
    AppPaths,
    clear_migration_source,
    ensure_store,
    is_store,
    load_app_paths,
    looks_like_store,
    SHELL_VERSION_ENV,
    record_big_data,
    recorded_big_data,
)
from finesub_bootstrap.resources import ResourceManager
from finesub_bootstrap import system_tools

_CAPABILITY_REASONS = {
    "git": "optional: not needed by FineSub since the SQLite knowledge base",
    "yt-dlp": "URL input needs a downloader",
    "tokcount": "the LLM layer counts tokens locally",
}


#: What `doctor`, and a run that finds something missing, tell the user.
_PROVISIONING_HINT = "Run `finesub setup` to provision what is missing."

#: Where the source install is documented. A CLI user installed from PyPI and
#: has no checkout, so the way out has to be a URL, not a repo-relative path.
REPO_INSTALL_DOC = (
    "https://github.com/caca2331/finesub/blob/main/docs/manual/guide/source-install.md"
)

#: How the platforms that the managed runtime does not provision are named in
#: that document. The runtime is Windows-only because the locked dependency
#: set, the tool archives and the interpreter layout all are; the pipeline
#: itself is not, so these platforms have a source install -- which is the
#: whole content of this message. ⚠ Deliberately says nothing about which
#: CTranslate2 wheels are published: that changes, and the document is where
#: it is maintained.
_SOURCE_INSTALL_PLATFORMS = {
    "darwin": "macOS",
    "linux": "Linux",
}


def _unsupported_platform_message() -> str:
    for prefix, name in _SOURCE_INSTALL_PLATFORMS.items():
        if sys.platform.startswith(prefix):
            platform_name = name
            break
    else:
        platform_name = sys.platform
    return (
        f"The FineSub managed runtime provisions Windows x64 only, so it cannot "
        f"set itself up on {platform_name}.\n"
        f"The pipeline is not Windows-only: install it from a source checkout, "
        f"where you pick the PyTorch build and the patched CTranslate2 for your "
        f"platform yourself.\n"
        f"  {REPO_INSTALL_DOC}  (section 「其他平台：Linux、AMD、macOS」)"
    )

class RunInterrupted(KeyboardInterrupt):
    """The runtime child ended after a Ctrl-C reached it.

    Still a KeyboardInterrupt, so everything between here and the front end
    unwinds as it did when the interrupt itself came through: the task index
    files the run as ``interrupted`` and no failure diagnosis runs. It also
    carries the child's exit status, which is what the front end returns.
    """

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


def _wait_through_interrupts(
    process: subprocess.Popen,
) -> tuple[int, bool]:
    """The child's exit status, and whether a Ctrl-C arrived meanwhile.

    The console delivers Ctrl-C to the child as well, and the child decides
    what it means: the first one finishes the stages in flight and skips the
    rest, a second one stops at once. `subprocess.call` killed it 0.25 s after
    the first (CPython's `Popen.wait` on an interrupt), so a stage hours in
    was thrown away and the batch never recorded where it stopped. Here the
    launcher only notes the interrupt and keeps waiting.
    """

    interrupted = False
    while True:
        try:
            status = process.wait()
        except KeyboardInterrupt:
            interrupted = True
            continue
        # A POSIX child ended by a signal reports minus its number; a shell
        # says 128 + signal, and a negative exit status wraps to garbage.
        return (status if status >= 0 else 128 - status), interrupted


#: Column the description starts at in rendered help.
_HELP_COLUMN = 42


@dataclass(frozen=True, slots=True)
class Command:
    """One `finesub` subcommand: how to run it, and how to say so.

    Dispatch and help used to be separate lists -- an if-chain here and a
    hand-written USAGE string in the front end -- so they drifted: the CLI's
    help never mentioned `agent-task`. One table, and `test_shell_commands.py`
    holds the help to it.
    """

    name: str
    #: `Shell` method that runs it. Empty when `runtime_module` handles it.
    method: str = ""
    #: Module `run_in_runtime` executes for the commands that are thin wrappers
    #: around something living in the managed runtime.
    runtime_module: str = ""
    #: Help rows as (left column, description). Multi-row entries carry their
    #: own left-column indentation so continuations line up under the command.
    help: tuple[tuple[str, str], ...] = ()


#: Where a bare `finesub <args...>` goes. A constant, not two literals: the
#: string is only resolved when a user runs something, so a moved module fails
#: at that moment and nowhere earlier -- `test_shell_commands` asserts this one
#: is importable for the same reason it asserts the table's.
PIPELINE_MODULE = "finesub.pipeline"
#: Runs `finesub knowledge ...`; its `glossary fetch` is what installs the kb-phonetic add-on (`addons`).
KNOWLEDGE_MODULE = "finesub.llm.knowledge"

# `batch` is deliberately absent: the bare form takes any number of sources
# (and --manifest), so a separate subcommand would only restate a distinction
# the pipeline no longer makes (owner 2026-08-30).
COMMANDS: tuple[Command, ...] = (
    Command(
        name="setup",
        method="setup",
        help=(
            ("finesub setup [--dirs-only]", "Provision the runtime without running"),
            ("              [--data-dir DIR]", "(--dirs-only only settles where the"),
            ("", "big files go, downloading nothing)"),
            ("finesub setup --repair", "Rebuild the runtime from the lock"),
        ),
    ),
    Command(
        name="doctor",
        method="doctor",
        help=(
            ("finesub doctor [--verify-hashes]", "Show runtime status and paths"),
            ("", "(--verify-hashes also checks file contents)"),
        ),
    ),
    Command(
        name="agent-clean",
        method="agent_clean",
        help=(
            (
                "finesub agent-clean [--all-domains]",
                "Remove retained failed-agent evidence",
            ),
        ),
    ),
    Command(
        name="agent-ping",
        runtime_module="finesub.llm.agent.agent_ping",
        help=(
            (
                "finesub agent-ping [--tier TIER]",
                "Check whether each installed agent CLI",
            ),
            ("", "still answers (spends a little quota)"),
        ),
    ),
    Command(
        name="agent-codex-login",
        runtime_module="finesub.llm.agent.codex_login",
        help=(
            (
                "finesub agent-codex-login [--status]",
                "Give FineSub's Codex calls a login of",
            ),
            ("                          [--logout]", "their own, apart from your ~/.codex"),
        ),
    ),
    Command(
        name="agent-join",
        runtime_module="finesub.llm.agent.agent_join",
        help=(
            (
                "finesub agent-join <assignment-root>",
                "Print the prompt that lets your own",
            ),
            ("", "agent serve a waiting run"),
        ),
    ),
    Command(
        name="agent-task",
        runtime_module="finesub.llm.agent.agent_task_control",
        help=(
            (
                "finesub agent-task <subcommand>",
                "Inspect and steer durable agent tasks",
            ),
            ("", "(status, next-task, submit, ...)"),
        ),
    ),
    Command(
        name="knowledge",
        runtime_module="finesub.llm.knowledge",
        help=(
            (
                "finesub knowledge <subcommand>",
                "Read and edit the knowledge base",
            ),
            ("", "(show, log, edit, ingest, report, ...)"),
        ),
    ),
    Command(
        name="knowledge-update",
        runtime_module="finesub.llm.knowledge.update",
        help=(
            (
                "finesub knowledge-update <final-srt>",
                "Feed a finished task back into the",
            ),
            ("                    [--refined-srt F]", "knowledge base without rerunning"),
            ("", "the pipeline"),
        ),
    ),
    Command(
        name="knowledge-share",
        runtime_module="finesub.llm.knowledge.share",
        help=(
            (
                "finesub knowledge-share <subcommand>",
                "Exchange entries with a shared",
            ),
            ("", "server (mark, push, pull, ...)"),
        ),
    ),
    Command(
        name="side-tracks",
        runtime_module="finesub.llm.side_tracks",
        help=(
            (
                "finesub side-tracks add <file> <source>",
                "Build a side-track file for",
            ),
            ("", "--side-track from a work's subtitles"),
            ("", "or a stream's chat"),
        ),
    ),
    Command(
        name="telemetry",
        method="telemetry",
        help=(
            (
                "finesub telemetry [status|on|off|show|send|reset-id]",
                "Anonymous usage data: what would be",
            ),
            ("", "sent, send it now, or switch it off"),
        ),
    ),
    Command(
        name="keys",
        method="keys",
        help=(
            ("finesub keys [--reveal|--out FILE]", "Show API keys (masked by default);"),
            ("", "export plaintext before switching"),
            ("", "machines or reinstalling Windows"),
        ),
    ),
    Command(
        name="quota",
        runtime_module="finesub.quota_command",
        help=(
            ("finesub quota [thaw NAME...|--all]", "List the cloud-ASR keys set aside for"),
            ("", "their quota; thaw puts them back early"),
        ),
    ),
    Command(
        name="relocate",
        method="relocate",
        help=(
            (
                "finesub relocate [--show|<dir>|--reset]",
                "Move models/downloads/subtitles and",
            ),
            ("", "failed-agent evidence to"),
            ("", "another directory (the runtime stays"),
            ("", "beside the app)"),
        ),
    ),
    Command(
        name="uninstall",
        method="uninstall",
        help=(
            (
                "finesub uninstall [--purge-tasks]",
                "Remove the managed runtime, models",
            ),
            ("               [--purge-user-data]", "and downloads; finished subtitles and"),
            ("", "personal data only with the flags"),
        ),
    ),
)

COMMANDS_BY_NAME = {command.name: command for command in COMMANDS}

#: `agent-clean` runs on this interpreter instead of going through
#: `run_in_runtime` (see `Shell.agent_clean` for why), so its module is not a
#: `runtime_module` on the table above. Named here so the same guard covers it:
#: a moved module leaves the string pointing at nothing and nothing fails until
#: someone runs the command.
AGENT_CLEANUP_MODULE = "finesub.llm.agent.agent_cleanup"
#: `telemetry` runs on this interpreter too, for the same reason: switching it
#: off must work with no runtime, and must not install one.
TELEMETRY_MODULE = "finesub.telemetry"
#: `doctor`'s telemetry line comes from a subprocess: this package may not import `finesub`.
TELEMETRY_STATUS_TIMEOUT_SECONDS = 10

#: The default branch: anything that is not a subcommand is a pipeline run.
#: Listed first in help, and deliberately not a `Command` -- there is no name
#: to dispatch on, and the comparison in `test_shell.py` is about commands.
_PIPELINE_HELP_ROW = (
    "finesub <input> [pipeline options...]",
    "Run the pipeline (asr-pipeline flags)",
)

USAGE_HEADER = "FineSub — local long-form audio to subtitles.\n\nUsage:\n"


def _help_row(left: str, right: str) -> str:
    return f"  {left.ljust(_HELP_COLUMN - 2)}{right}".rstrip()


def render_usage() -> str:
    """The Usage block, from the table above.

    The front end supplies whatever else its help says -- the CLI wheel
    documents `FINESUB_HOME` -- because that is about the front end, not about
    the commands.
    """

    rows = [_help_row(*_PIPELINE_HELP_ROW)]
    for command in COMMANDS:
        rows.extend(_help_row(left, right) for left, right in command.help)
    return USAGE_HEADER + "\n".join(rows) + "\n"


def run_arguments_problem(arguments: Sequence[str]) -> str:
    """What makes this command line no run at all, or "". Only what is certain: the pipeline's parser judges the rest."""

    runnable = _runs_several(arguments) or bool({"-h", "--help"} & set(arguments))
    for token in arguments:
        if token == "--":
            return ""
        # As argparse reads them: a token with a space, a lone dash or a negative number is a value, not an option.
        if not token.startswith("-") or " " in token or re.fullmatch(r"-|-\d+(\.\d*)?|-\.\d+", token):
            runnable = True  # a source, or an option's value: which one takes knowing the parser
            continue
        name = token.split("=", 1)[0]
        known = (
            any(option.startswith(name) for option in RUN_OPTIONS)
            if token.startswith("--")
            else token[:2] in RUN_OPTIONS
        )
        if not known:
            close = difflib.get_close_matches(name, RUN_OPTIONS, n=1)
            return f"没有 {name} 这个选项" + (f"，是不是 {close[0]}？" if close else "。")
    return "" if runnable else "没有给要转写的文件或网址。"


@dataclass(frozen=True, slots=True)
class _RunPlan:
    """Where one pipeline run writes, and where its result is wanted."""

    task_id: str
    source: str
    stage: str
    #: The command line as the pipeline will receive it. Identical to what the
    #: user typed whenever they named an output; `-o` is only ever *added*,
    #: never rewritten, so a run they placed happens where they placed it.
    arguments: list[str]
    #: The final SRT this run is configured to produce -- the user's path when
    #: they gave one, otherwise the task directory's. Every other artifact is
    #: derived from it, so it also says which folder fills up during the run.
    output: Path
    #: The name that actually affected this run. The pipeline ignores --name
    #: when -o is explicit, so history must not claim the ignored value ran.
    recorded_name: str = ""
    #: The index entry this run continues, if it continues one. Carried so its
    #: creation time survives when the CLI writes the effective configuration
    #: that a later rerun of the same source will read.
    matched: dict | None = None


#: Beyond this, continuing a task says how old the work it is about to reuse
#: is. Deliberately a *note*, not the pipeline's `--resume-batch` refusal: an
#: id-less batch resume picks a run the user did not name, so a week-old one is
#: a surprise, while `finesub <the same source>` names its own task and
#: continuing it IS the exist-skip rerun -- gating that would gate the feature.
#: The number matches `finesub.batch_state.STALE_RESUME_DAYS`; it cannot be
#: imported from there, since nothing in this package may import the main one.
STALE_TASK_DAYS = 7


#: Flags that make a run a batch whatever else is on the line.
_BATCH_FLAGS = ("--manifest", "--resume-batch")


def _runs_several(arguments: Sequence[str]) -> bool:
    """Whether this command line runs several items rather than one task.

    Counted from the LEADING run of bare arguments, which is this front end's
    existing contract ("the source has to come first") and the only way to
    count sources without a table of which of the pipeline's forty-odd flags
    take a value -- the table `_plan_run` refuses to keep for the same reason.
    A source hidden behind a flag (`finesub a.wav --language en b.wav`) is
    therefore not seen here; the pipeline still refuses it, loudly.
    """

    for argument in arguments:
        name = argument.split("=", 1)[0]
        # Shortened as argparse allows: `--resume` is `--resume-batch`.
        if name in _BATCH_FLAGS or (
            name.startswith("--")
            and len(meant := [option for option in RUN_OPTIONS if option.startswith(name)]) == 1
            and meant[0] in _BATCH_FLAGS
        ):
            return True
    leading = 0
    for argument in arguments:
        if argument.startswith("-"):
            break
        leading += 1
    return leading > 1


def _stale_note(match: Mapping[str, object] | None) -> str:
    """" (last run N days ago)", when the reused artifacts have been sitting."""

    stamp = (match or {}).get("updated_at")
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
        return ""
    days = (time.time() - float(stamp)) / 86400
    return f" (last run {days:.0f} days ago)" if days > STALE_TASK_DAYS else ""


def _flag_value(arguments: Sequence[str], *names: str) -> str | None:
    """The value of `--flag value` or `--flag=value`, last occurrence winning.

    Reads only the flags it is asked about.
    """

    found: str | None = None
    for index, argument in enumerate(arguments):
        if argument in names and index + 1 < len(arguments):
            found = arguments[index + 1]
        else:
            for name in names:
                if argument.startswith(f"{name}="):
                    found = argument.split("=", 1)[1]
    return found


def _boolean_flag(
    arguments: Sequence[str],
    *,
    enabled: tuple[str, ...],
    disabled: tuple[str, ...],
) -> bool | None:
    """The last of ``enabled`` / ``disabled`` given, or None when neither is."""

    value = None
    for argument in arguments:
        if argument in enabled:
            value = True
        elif argument in disabled:
            value = False
    return value


def _int_or_raw(value: str | None) -> int | str | None:
    """A typed integer as a number, like the other numeric fields; anything
    else as typed, for the pipeline to refuse."""

    return int(value) if value and value.strip().isdigit() else value


def _choice_flag(
    arguments: Sequence[str],
    name: str,
    choices: tuple[str, ...],
    *,
    any_case: bool = False,
) -> str | None:
    """The flag's value when it is one of ``choices``; None when absent or not one of them. ``any_case`` for a
    flag the backend reads in any case (``--device``): the value is recorded lower-cased."""

    value = _flag_value(arguments, name) or ""
    if any_case:
        value = value.strip().lower()
    return value if value in choices else None


def _number_flag(
    arguments: Sequence[str],
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> float | None:
    """The flag's value as a number within the bounds; None when absent or outside them."""

    value = _flag_value(arguments, name)
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    if strictly_positive and number <= 0:
        return None
    if minimum is not None and number < minimum:
        return None
    if maximum is not None and number > maximum:
        return None
    return number


def _integer_choice_flag(
    arguments: Sequence[str],
    name: str,
    choices: tuple[int, ...],
) -> int | None:
    """The flag's value when it is one of ``choices``; None when absent or not one of them."""

    value = _flag_value(arguments, name)
    if value is None:
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    return number if number in choices else None


#: The tier names, spelled out because this module is stdlib-only and cannot
#: import `finesub.speech.runtime.resources` (a thin `[harness]` install has no
#: speech stack at all). Only the *names* are duplicated -- what each tier means
#: and which one `auto` resolves to stay in the backend.
GPU_TIERS = ("entry", "standard", "high")


def _gpu_tier_flag(arguments: Sequence[str]) -> str | None:
    """`--gpu-tier` as given: a tier name or `auto`; None when absent or neither."""

    value = _flag_value(arguments, "--gpu-tier")
    if value is None:
        return None
    name = value.strip().lower()
    return name if name in (*GPU_TIERS, "auto") else None


def system_tool(resource_id: str):
    """A usable system copy of a managed tool, or None.

    Reusing what the machine already has keeps `finesub setup` from spending
    140 MB on a second ffmpeg. yt-dlp is never resolved this way: the pipeline
    imports it from the managed interpreter, which cannot see the user's
    site-packages.
    """

    finder = {
        "ffmpeg": system_tools.find_system_ffmpeg,
        "git": system_tools.find_system_git,
        "tokcount": system_tools.find_system_token_counter,
    }.get(resource_id)
    return finder() if finder is not None else None


class Shell:
    """Subcommands over one managed FineSub install."""

    def __init__(
        self,
        *,
        paths: AppPaths,
        resources: ResourceManager,
        runtime: RuntimeEnvironment,
        ask_big_data_dir: Callable[[Path], Path | None] | None = None,
        version: str = "",
    ) -> None:
        self.paths = paths
        self.resources = resources
        self.runtime = runtime
        # The installed `finesub` version, from the CLI (this layer cannot ask
        # the distribution itself). Empty from a checkout: the runtime is then
        # checked before every run, since there is no version to have succeeded.
        self.version = version
        self._runtime_settings_cache: runtime_health.RuntimeSettings | None = None
        # Asked once, before the first download lands. A caller with no way to
        # ask (tests) leaves it None and the default location is taken.
        self.ask_big_data_dir = ask_big_data_dir
        # Probed at most once each. Finding a system tool means *running* it,
        # and the token counter
        # loads a vocabulary before it answers -- the reason its probe is
        # allowed 30 seconds. Four call sites ask about the same tool during
        # one run, and the answer cannot change inside a single command.
        self._system_tools: dict[str, object] = {}

    def dispatch(self, arguments: Sequence[str]) -> int:
        command, *rest = arguments
        # Windows looks for an executable in the working directory before PATH
        # (CreateProcess, and the tool probes' lookup, which then run what they
        # found): an `ffmpeg.exe` in a downloaded media folder would run. Set on
        # this process, so the launcher's own probes honour it (`processes.which`
        # covers the Pythons whose `shutil.which` ignores it), and inherited by
        # everything it starts.
        os.environ["NoDefaultCurrentDirectoryInExePath"] = "1"
        if command not in COMMANDS_BY_NAME:
            # Before the data directory, the lease and the runtime: on a new machine a mistyped option would
            # otherwise ask where the data goes and download gigabytes before the pipeline's parser refuses it.
            problem = run_arguments_problem(arguments)
            if problem:
                print(f"finesub: {problem}\n用法见 `finesub --help`。", file=sys.stderr)
                return 2
        if command != "uninstall":
            # Cheap (one small JSON read) and needed before anything touches
            # personal data -- which is everything except tearing it down.
            apply_pending(self.paths, log=_print_log)
        entry = COMMANDS_BY_NAME.get(command)
        if entry is None:
            return self.run_pipeline(list(arguments))
        if entry.runtime_module:
            return self.run_in_runtime(entry.runtime_module, rest)
        handler = getattr(self, entry.method)
        return handler(rest)

    # -- subcommands ----------------------------------------------------

    def _own_interpreter_environment(self) -> dict[str, str]:
        """The environment for a module run on this thin CLI's interpreter.

        The app's sources on the path, and the same location variables the
        pipeline gets (`shared_environment_overrides`): without them a custom
        FINESUB_HOME would leave the module reading another `config.toml` and
        another telemetry directory than the runs it describes.
        """

        source_paths = [str(self.runtime.app_source), str(self.runtime.app_source / "src")]
        existing = os.environ.get("PYTHONPATH")
        if existing:
            source_paths.append(existing)
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(source_paths)
        environment.update(shared_environment_overrides(self.paths))
        environment[SHELL_VERSION_ENV] = self.version
        return environment

    def agent_clean(self, arguments: Sequence[str]) -> int:
        """Run evidence cleanup on this thin CLI's own interpreter.

        This intentionally bypasses ``run_in_runtime``: cleanup must remain
        available when the managed runtime is absent or damaged and must not
        trigger provisioning merely to delete retained text evidence.
        """

        return subprocess.run(
            [sys.executable, "-m", AGENT_CLEANUP_MODULE, *arguments],
            cwd=self.runtime.app_source,
            env=self._own_interpreter_environment(),
            check=False,
        ).returncode

    def telemetry(self, arguments: Sequence[str]) -> int:
        """`finesub telemetry ...` on this interpreter, like `agent_clean`: no runtime needed, none installed."""

        return subprocess.run(
            [sys.executable, "-m", TELEMETRY_MODULE, *arguments],
            cwd=self.runtime.app_source,
            env=self._own_interpreter_environment(),
            check=False,
        ).returncode

    def _telemetry_report(self) -> str:
        try:
            completed = subprocess.run(
                [sys.executable, "-m", TELEMETRY_MODULE, "status", "--one-line"],
                cwd=self.runtime.app_source,
                env=self._own_interpreter_environment(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=TELEMETRY_STATUS_TIMEOUT_SECONDS,
                check=False,
                creationflags=no_window(),
            )
        except Exception as error:  # A diagnostic must not crash on its subject.
            return f"unknown ({type(error).__name__})"
        line = completed.stdout.strip().splitlines()
        return line[-1] if completed.returncode == 0 and line else "unknown"

    def setup(self, arguments: Sequence[str] = ()) -> int:
        """Provision this install, or -- with `--dirs-only` -- just place it.

        The two are separate because the installer script calls this. A full
        `setup` downloads and builds several GB, which would turn a one-line
        install command into a multi-minute one; `--dirs-only` records where
        the big files will go and returns, so the choice still happens during
        installation and the download still happens on first use.
        """

        rest = list(arguments)
        dirs_only = False
        repair = False
        requested: Path | None = None
        while rest:
            argument = rest.pop(0)
            if argument == "--dirs-only":
                dirs_only = True
            elif argument == "--repair":
                repair = True
            elif argument == "--data-dir":
                if not rest:
                    print("--data-dir needs a directory", file=sys.stderr)
                    return 2
                requested = Path(rest.pop(0))
            else:
                print(f"Unknown setup option: {argument}", file=sys.stderr)
                return 2

        try:
            self.settle_big_data_location(requested)
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return 2
        if dirs_only:
            if repair:
                print("--dirs-only and --repair do not go together", file=sys.stderr)
                return 2
            print(f"FineSub will keep models and downloads in {self.paths.big_data}")
            return 0
        if repair:
            return self._repair_runtime()
        if not self.ensure_ready(explicit=True):
            return 1
        print(f"FineSub runtime is ready under {self.paths.root}")
        return 0

    def _repair_runtime(self) -> int:
        """`setup --repair`: rebuild from the lock, whatever the checks say."""

        condition = self.runtime.condition()
        if condition == "absent":
            if not self.ensure_ready(explicit=True):
                return 1
            print(f"FineSub runtime is ready under {self.paths.root}")
            return 0
        self.ensure_ready(explicit=True, runtime=False)
        if self._in_use(holds_lease=False):
            return 1
        report = self.runtime.check()
        lines = ["正在按锁重建运行环境（几分钟；装完逐个文件核对哈希）。"]
        lines += self._loss_lines(report, include_versions=condition != "outdated")
        print("\n".join(lines), file=sys.stderr)
        if not self._rebuild(holds_lease=False, verify_hashes=True):
            return 1
        print(f"FineSub runtime is ready under {self.paths.root}")
        return 0

    # -- first-run location ---------------------------------------------

    def is_new_install(self) -> bool:
        """Whether this machine has never been provisioned here.

        Four conditions, all of them "nothing of ours is here yet". `runtime`
        counts: if it exists, this machine was provisioned before and a missing
        `locations.json` is a damaged record, not a new install -- asking then
        would offer to move data the user never said had moved.
        """

        if recorded_big_data(self.paths.data_root) is not None:
            return False
        default_root = self.paths.root
        if is_store(default_root) or looks_like_store(default_root):
            return False
        if (default_root / "runtime").exists():
            return False
        return not any(
            (default_root / name).exists() for name in BIG_DATA_NAMES
        )

    def settle_big_data_location(self, requested: Path | None = None) -> None:
        """Decide, once, where the big files go -- before anything downloads.

        Order: an explicit `--data-dir`, then the environment, then whatever
        the front end's prompt returns, then the default. A location that is
        already recorded ends this immediately: moving an existing store is
        `relocate`, and doing it silently from a setup command would be a
        several-GB surprise.
        """

        already_placed = not self.is_new_install()
        if requested is not None and already_placed:
            raise ValueError(
                "已经有数据目录了，不能再用 --data-dir 指定；"
                "要搬到别处请用 `finesub relocate <目录>`。"
            )
        if already_placed:
            return
        # Said before anything downloads, the one time it is cheap to act on:
        # the runtime follows the root and cannot be moved on its own.
        problem = runtime_health.non_ascii_path_problem([self.paths.root])
        if problem:
            print(f"提示：{problem}", file=sys.stderr)
        chosen = requested
        if chosen is None:
            from_environment = os.environ.get("FINESUB_BIG_DATA_DIR", "").strip()
            if from_environment:
                chosen = Path(from_environment)
        if chosen is None and self.ask_big_data_dir is not None:
            chosen = self.ask_big_data_dir(self.paths.root)
        destination = (
            self.paths.big_data
            if chosen is None
            else self._checked_destination(chosen, force=False)
        )
        if destination == self.paths.big_data:
            # Accepting the default is an answer too, and it has to be written
            # down: otherwise the installer asks, records nothing, and the
            # first real run asks the same question again.
            ensure_store(self.paths, log=_print_log)
            return
        candidate = self.paths.with_big_data(destination)
        # Create and record before downloading, then re-read: another first run
        # may have registered a location while this one was still asking, and
        # `ensure_store` adopts theirs rather than leaving a duplicate copy of
        # several GB behind.
        ensure_store(candidate, log=_print_log)
        self.paths = load_app_paths(self.paths.root, data_root=self.paths.data_root)
        if destination.anchor.lower() != self.paths.runtime.anchor.lower():
            print(
                f"注意：{destination} 与运行环境（{self.paths.runtime}）不在同一磁盘，"
                "缓存与运行环境将无法共享存储，预计多占用约 5 GB。"
                "若目的是给系统盘腾空间，建议安装前设置 FINESUB_HOME 把整个 FineSub "
                "放到那块盘上。",
                file=sys.stderr,
            )

    def doctor(self, arguments: Sequence[str] = ()) -> int:
        verify_hashes = False
        for argument in arguments:
            if argument != "--verify-hashes":
                print(f"Unknown doctor option: {argument}", file=sys.stderr)
                return 2
            verify_hashes = True
        # The diagnostic must not trust the instant filesystem check: it exists
        # for exactly the damage inside packages that check cannot see. Takes a
        # few seconds (spawns the runtime Python and imports the whole stack).
        runtime_status = self.runtime.status(force_probe=True)
        # Reports only. Repairing is `setup --repair`, which the line says.
        report = (
            self.runtime.check(verify_hashes=verify_hashes)
            if runtime_status.state == "ready"
            else None
        )
        try:
            uv_location = str(self.runtime.uv_executable())
        except Exception as error:  # A diagnostic must not crash on its subject.
            uv_location = f"missing ({error})"
        print(f"home         {self.paths.root}")
        print(f"user-data    {self.paths.user_data}")
        print(f"data         {self.paths.big_data}{_relocated_note(self.paths)}")
        for label, directory in (
            ("models", self.paths.models),
            ("cache", self.paths.cache),
            ("tasks", self.paths.tasks),
        ):
            print(f"{label:<12} {directory} {_directory_size(directory)}")
        print(
            f"runtime      {runtime_status.state}"
            + (f" ({runtime_status.detail})" if runtime_status.detail else "")
        )
        print(f"uv           {uv_location}")
        print(f"integrity    {self._integrity_line(report, verify_hashes=verify_hashes)}")
        path_problem = runtime_health.non_ascii_path_problem(self._managed_roots())
        if path_problem:
            print(f"paths        {path_problem}")
        for line in self._activity_report():
            print(line)
        print(f"download     {self._download_route_report()}")
        print(f"env-keys     {self._env_keys_report()}")
        print(f"telemetry    {self._telemetry_report()}")
        for resource_id, note in (
            ("ffmpeg", ""),
            ("git", "optional: no longer used (knowledge base is SQLite)"),
            ("yt-dlp", "installed on demand: URL input"),
            ("tokcount", "optional: offline token counting for the LLM layer"),
        ):
            print(f"{resource_id:<12} {self._tool_report(resource_id, note)}")
        for addon in addons.ADDONS:
            print(f"{addon.id:<12} {self._addon_report(addon)}")
        # Only ffmpeg and the runtime gate an ordinary run; the on-demand tools
        # are reported for diagnosis, not counted as failures.
        ready = (
            runtime_status.state == "ready"
            and self._tool_state("ffmpeg") == "ready"
            and not (report is not None and report.mismatched)
        )
        if not ready:
            print(f"\n{_PROVISIONING_HINT}")
        return 0 if ready else 1

    @staticmethod
    def _integrity_line(
        report: runtime_health.RuntimeReport | None, *, verify_hashes: bool
    ) -> str:
        if report is None:
            return "not checked (runtime not ready, a development environment, or no readable lock)"
        if report.mismatched:
            return (
                "与锁不一致：" + "；".join(report.problems())
                + f"。修复：{runtime_health.repair_command()}"
            )
        scope = "files and contents" if verify_hashes else "files present"
        return f"ok ({scope} match the lock)"

    def _managed_roots(self) -> list[Path]:
        return [self.paths.runtime, self.paths.models, self.paths.cache]

    def _activity_report(self) -> list[str]:
        """Who is using this store right now.

        `relocate` and `uninstall` refuse while anything is running, and the
        next question a person asks is which thing. Runs are counted rather
        than named -- their lease ids are hashed into the file name, so a count
        is all that survives -- while tasks are named from the lease each
        holder writes beside its lock.

        It reports every condition those two commands actually test, not just
        the leases. Saying `idle` while `relocate` refuses would leave the user
        exactly where they started, which is the whole point of this line.
        """

        runs = active_run_count(self.paths.user_data)
        held = held_task_leases(self.paths.tasks)
        legacy = not try_lock(active_lock_path(self.paths.tasks))
        installing = not try_lock(self.paths.runtime / ".install.lock")
        if not (runs or held or legacy or installing):
            return [f"{'activity':<12} idle"]
        lines = [f"{'activity':<12} {runs} 个运行实例，{len(held)} 个任务被占用"]
        lines += [f"{'':<12} {_task_holder(lock, record)}" for lock, record in held]
        if legacy and not runs:
            # A current run holds this too, so it is only worth a line of its
            # own when it is the sole evidence -- a version predating leases.
            lines.append(f"{'':<12} 另有一个不带租约的旧版本任务（.active.lock）")
        if installing:
            lines.append(f"{'':<12} 安装或更新正在进行（.install.lock）")
        return lines

    def _busy_note(self) -> str:
        """The holders, appended to a refusal, when they left names behind.

        Empty is a normal outcome, not a bug to report: a run that published
        an activity lease without owning a task -- planning, downloading, an
        older version -- is invisible here by construction.
        """

        named = [
            describe_lease(record)
            for _, record in held_task_leases(self.paths.tasks)
            if record
        ]
        # No brackets of our own: `describe_lease` already ends in a
        # parenthesised pid and start time, and wrapping that nested them.
        return f"当前占用：{'；'.join(named)}" if named else ""

    def _download_route_report(self) -> str:
        """Which entry points a download would use, without testing them.

        A diagnostic reports configuration; verifying a mirror means fetching
        several GB from it, which is not something `doctor` should do behind
        the user's back.
        """

        from finesub_bootstrap import download_routes

        try:
            # Never probes: a diagnostic reports what is configured and what
            # was already decided. Reaching out to a public endpoint is a
            # network call the user did not ask this command to make.
            decision = download_routes.resolve_region(
                self.paths.data_root, probe=lambda: None
            )
        except Exception as error:  # A diagnostic must not crash on its subject.
            return f"unknown ({error})"
        parts = [decision.describe()]
        for resource_class in ("pypi", "huggingface", "github"):
            if download_routes.is_degraded(self.paths.data_root, resource_class):
                parts.append(f"{resource_class}=已停用（连续失败）")
                continue
            mirror = download_routes.active_mirror(
                self.paths.data_root, resource_class, decision.region
            )
            parts.append(f"{resource_class}={_safe_host(mirror) or '官方源'}")
        return "  ".join(parts)

    def _env_keys_report(self) -> str:
        status = secrets.env_status(self.paths.user_data / ".env")
        if not status:
            return "none"
        counts = {state: 0 for state in ("protected", "plaintext", "unreadable")}
        for state in status.values():
            counts[state] = counts.get(state, 0) + 1
        return " / ".join(f"{state} ({count})" for state, count in counts.items())

    def keys(self, arguments: Sequence[str]) -> int:
        """Show configured API keys: masked by default, plaintext on request.

        Masked output survives screenshots and screen shares; `--reveal` goes
        to stdout only (never argv, never a file the user forgets to delete),
        in `NAME=value` form so it can be pasted straight into another `.env`.
        `--out FILE` exists for the machine-transfer flow, with a loud warning.
        """

        reveal = False
        out_file: Path | None = None
        rest = list(arguments)
        while rest:
            argument = rest.pop(0)
            if argument == "--reveal":
                reveal = True
            elif argument == "--out":
                if not rest:
                    print("--out needs a file path", file=sys.stderr)
                    return 2
                out_file = Path(rest.pop(0))
            else:
                print(f"Unknown keys option: {argument}", file=sys.stderr)
                return 2

        env_path = self.paths.user_data / ".env"
        values = secrets.export_env_file(env_path)
        status = secrets.env_status(env_path)
        if not status:
            print("尚未配置任何 API key。")
            return 0
        unreadable = [name for name in status if name not in values]
        if unreadable:
            print(
                f"无法在本机解密：{', '.join(unreadable)}（绑定的是原机器的"
                "Windows 账户；请在原机器上导出）",
                file=sys.stderr,
            )

        if out_file is not None:
            lines = [f"{name}={values[name]}" for name in status if name in values]
            out_file.write_text(
                "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
            )
            print(
                f"明文密钥已写入 {out_file}。它不受任何保护——"
                "用完请立即删除。",
                file=sys.stderr,
            )
            return 0

        for name in status:
            if name not in values:
                continue
            if reveal:
                print(f"{name}={values[name]}")
                continue
            entries = secrets.iter_entries(values[name])
            if not entries:
                print(f"{name:<13} (空)")
                continue
            shown = "  ".join(
                f"{label}={secrets.masked(key)}" if label else secrets.masked(key)
                for label, key in entries
            )
            note = "" if status[name] == "protected" else "  [明文]"
            print(f"{name:<13} {shown}{note}")
        if not reveal:
            print("\n完整明文：finesub keys --reveal（换机/重装前先导出）")
        return 0

    def uninstall(self, arguments: Sequence[str]) -> int:
        """Remove this installation, in three separately-decided pieces.

        Sorted by whether the data can be recreated rather than by where it
        sits: the runtime, models and downloads are rebuildable and go by
        default; finished subtitles and personal data are not, and go only when
        asked. The rebuildable half is *also* kept by default once it has been
        pointed somewhere else, because then another installation is probably
        reading it -- leaving a few GB behind costs disk, deleting someone
        else's copy costs them a download.
        """

        known = {"--purge-user-data", "--purge-tasks", "--keep-big-data", "--purge-big-data"}
        unknown = [argument for argument in arguments if argument not in known]
        if unknown:
            print(f"Unknown uninstall options: {unknown}", file=sys.stderr)
            return 2
        shared_store = self.paths.big_data != self.paths.root
        purge_big_data = (
            "--purge-big-data" in arguments
            if "--purge-big-data" in arguments or "--keep-big-data" in arguments
            else not shared_store
        )
        targets: list[Path] = [self.paths.runtime]
        if purge_big_data:
            targets += [
                self.paths.models,
                self.paths.cache,
                self.paths.agent_capsules,
            ]
        if "--purge-tasks" in arguments:
            targets.append(self.paths.tasks)
        purge_user_data = "--purge-user-data" in arguments
        failures: list[str] = []
        barrier = ExitStack()
        try:
            barrier.enter_context(
                holding_activity_barrier(
                    self.paths.user_data,
                    legacy_active_lock=active_lock_path(self.paths.tasks),
                    timeout=0,
                )
            )
        except (OSError, LockUnavailable):
            barrier.close()
            print(
                "FineSub 正在运行（有任务或本地 agent 在活动），请先等它结束再卸载。"
                + self._busy_note(),
                file=sys.stderr,
            )
            return 1
        with barrier:
            for target in targets:
                if not os.path.lexists(target):
                    continue
                try:
                    remove_tree(target)
                    print(f"removed {target}")
                except OSError as error:
                    failures.append(f"{target}: {error}")
            if purge_big_data:
                # FineSub up to 0.7.3 registered agy projects inside the capsule
                # store, and agy has no unregister command; sweep those records.
                for record in remove_project_records_under([self.paths.agent_capsules]):
                    print(f"removed agy project record {record}")
        # The activity gate itself lives in user-data and cannot be removed on
        # Windows while the barrier holds its file handle. Delete this final
        # root only after every agent-sensitive target is gone and the gate is
        # released.
        if purge_user_data and os.path.lexists(self.paths.user_data):
            try:
                remove_tree(self.paths.user_data)
                print(f"removed {self.paths.user_data}")
            except OSError as error:
                failures.append(f"{self.paths.user_data}: {error}")
        for directory in (self.paths.big_data, self.paths.root):
            try:
                directory.rmdir()
            except OSError:
                pass  # Not empty, or shared with another installation.
        if failures:
            print(
                "Some paths could not be removed (close running FineSub "
                "processes and retry):",
                file=sys.stderr,
            )
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            return 1
        if not purge_big_data:
            print(
                f"Kept models and downloads at {self.paths.big_data} "
                "(shared with other FineSub installations; "
                "pass --purge-big-data to remove them)."
            )
            if os.path.lexists(self.paths.agent_capsules):
                print(
                    f"Kept local-agent failure evidence at "
                    f"{self.paths.agent_capsules}. Run `finesub agent-clean` "
                    "from an installation using this store, or pass "
                    "--purge-big-data, to remove it."
                )
        if "--purge-tasks" not in arguments and os.path.lexists(self.paths.tasks):
            print(
                f"Kept finished subtitles at {self.paths.tasks} "
                "(pass --purge-tasks to remove them)."
            )
        if "--purge-user-data" not in arguments:
            print(
                f"Kept personal data at {self.paths.user_data} "
                "(pass --purge-user-data to remove it)."
            )
        return 0

    def relocate(self, arguments: Sequence[str]) -> int:
        """Move big data, including local-agent evidence, to another directory.

        Only the big-data root moves. The runtime stays with the installation
        on purpose: it is bound to this version, and uv hardlinks its packages
        out of the download cache, so putting the two on different drives turns
        one 5GB copy into two.
        """

        if "--show" in arguments or not arguments:
            print(f"data     {self.paths.big_data}{_relocated_note(self.paths)}")
            for label, directory in (
                ("models", self.paths.models),
                ("cache", self.paths.cache),
                ("tasks", self.paths.tasks),
                ("agents", self.paths.agent_capsules),
            ):
                print(f"{label:<8} {directory} {_directory_size(directory)}")
            print(f"runtime  {self.paths.runtime} (always beside the app)")
            return 0
        destination = (
            self.paths.root
            if "--reset" in arguments
            else Path(arguments[0]).expanduser()
        )
        force = "--force" in arguments
        try:
            destination = self._checked_destination(destination, force=force)
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return 2
        if destination == self.paths.big_data:
            print(f"Already there: {destination}")
            return 0
        stack = ExitStack()
        try:
            stack.enter_context(
                holding_activity_barrier(
                    self.paths.user_data,
                    legacy_active_lock=active_lock_path(self.paths.tasks),
                    timeout=0,
                )
            )
            stack.enter_context(
                holding_lock(
                    self.paths.runtime / ".install.lock", timeout=0
                )
            )
        except (OSError, LockUnavailable):
            stack.close()
            print(
                "FineSub 正在运行（有任务或安装在进行），请先等它结束再搬。"
                + self._busy_note(),
                file=sys.stderr,
            )
            return 1
        with stack:
            return self._relocate_when_idle(destination)

    def _relocate_when_idle(self, destination: Path) -> int:
        """Move the big-data tree while the activity barrier is held."""

        if destination.anchor.lower() != self.paths.runtime.anchor.lower():
            print(
                f"注意：{destination} 与运行环境（{self.paths.runtime}）不在同一磁盘，"
                "缓存与运行环境将无法共享存储，预计多占用约 5 GB。"
                "若目的是给系统盘腾空间，建议整个 FineSub 文件夹一起搬。",
                file=sys.stderr,
            )
        relocated = self.paths.with_big_data(destination)
        source_root = self.paths.big_data
        # Mark the destination a store before anything lands in it, so a crash
        # part-way leaves a directory the next start recognises rather than a
        # pile of unattributed files.
        ensure_store(relocated, log=_print_log)
        # Record the destination *before* moving, keeping the old root
        # searchable until the move is confirmed. Recording afterwards could
        # not be crash-safe: on one volume move_store is a rename, so the
        # source is gone the moment it succeeds, and dying before the record
        # left tasks/ somewhere nothing pointed at.
        record_big_data(
            self.paths.data_root, destination, migrating_from=source_root
        )
        moved, leftovers = move_store(source_root, destination, BIG_DATA_NAMES)
        for leftover in leftovers:
            remove_tree(leftover)
        clear_migration_source(self.paths.data_root)
        self.paths = relocated
        print(
            f"moved {', '.join(moved)} to {destination}"
            if moved
            else f"registered {destination}"
        )
        return 0

    def _checked_destination(self, destination: Path, *, force: bool) -> Path:
        expanded = destination.expanduser()
        # Checked before resolving, not after: `resolve()` makes everything
        # absolute by anchoring it to the current directory, so the test that
        # used to sit below it could never fire -- `finesub relocate data`
        # silently moved several GB into whatever directory the user happened
        # to be standing in.
        if not expanded.is_absolute():
            raise ValueError(f"需要绝对路径：{destination}")
        resolved = expanded.resolve()
        if resolved != self.paths.root and _is_within(resolved, self.paths.root):
            raise ValueError(f"不能放在安装目录里面：{resolved}")
        if _is_within(resolved, self.paths.user_data):
            raise ValueError(f"不能放在个人数据目录里面：{resolved}")
        if resolved != self.paths.root and _is_within(self.paths.runtime, resolved):
            # The install root is exempt: it is the default location, and the
            # runtime lives inside it by definition -- which is exactly what
            # `--reset` asks for.
            raise ValueError(f"不能把运行环境包进去：{resolved}")
        if (
            resolved.exists()
            and any(resolved.iterdir())
            and not is_store(resolved)
            and not looks_like_store(resolved)
        ):
            raise ValueError(
                f"目标目录已有内容且不是 FineSub 数据目录：{resolved}"
            )
        return resolved

    def _nothing_is_running(self) -> bool:
        return activity_is_idle(
            self.paths.user_data,
            legacy_active_lock=active_lock_path(self.paths.tasks),
        ) and try_lock(
            self.paths.runtime / ".install.lock"
        )

    def run_pipeline(self, arguments: Sequence[str]) -> int:
        """One transcription, recorded in the shared task index.

        Every run is filed in the shared task index. Without `-o`,
        its workspace is `tasks/<task-id>`; an explicit `-o` remains the
        workspace, with the records copied back under that task id afterwards.
        A rerun of the same source can therefore find work worth reusing
        whichever front end started it.

        `-o` is honoured literally: the run happens where the user said, and
        the artifacts appear there as they are produced. Watching a folder fill
        up is how a two-hour job shows progress, and a run that dies at the
        translation stage leaves its finished transcript somewhere the user is
        already looking. Afterwards the ASR result and the correction records
        are copied into the task directory, so continuing this work later does
        not depend on a folder we do not own.
        """

        # Before planning, not after. A first run settles which disk the big
        # files go on, and that rebuilds `self.paths` when the answer is not
        # the default -- so planning first would resolve the task directory
        # under the location the user is about to reject, and the run would
        # land outside the store they chose. `ensure_ready` calls this again
        # and finds it already answered.
        self.settle_big_data_location()
        run_arguments = list(arguments)
        with self._announced_as_running():
            with self._claimed_run(run_arguments) as plan:
                status = self._planned_run(plan, run_arguments)
        # Outside the lease: a repair here must not count this run as another
        # user of the runtime.
        self._after_run(status)
        return status

    def _after_run(self, status: int) -> None:
        """Remember a success; look for a cause after a failure.

        Exit code 2 is a usage error and says nothing about the runtime.
        """

        if status == 0:
            runtime_health.record_success(self.runtime.runtime_root, self.version)
            return
        if status == 2:
            return
        path_problem = runtime_health.non_ascii_path_problem(self._managed_roots())
        if path_problem:
            print(f"提示：这次运行失败，可能与路径有关：{path_problem}", file=sys.stderr)
        if self.runtime.development_python is not None:
            return
        condition = self.runtime.condition()
        if condition in ("damaged", "outdated"):
            # Free to find out, and it may be why the run failed -- something
            # quarantined out of the runtime while it ran.
            self._replace_runtime(
                condition,
                explicit=False,
                holds_lease=False,
                fatal=False,
                after_failure=True,
            )
            return
        if condition != "ready" or self._runtime_settings().integrity_check == "off":
            return
        report = self.runtime.check()
        if report is not None and report.mismatched:
            self._replace_runtime(
                "mismatched",
                report=report,
                explicit=False,
                holds_lease=False,
                fatal=False,
                after_failure=True,
            )

    def _planned_run(
        self, plan: "_RunPlan | None", arguments: list[str]
    ) -> int:
        """Run a plan while its task-id lock is held by the caller."""

        if plan is None:
            return self.run_in_runtime(PIPELINE_MODULE, arguments)
        # Filed before it starts, not after it ends. A run killed part way
        # through -- Ctrl-C during the LLM stage, say -- would otherwise leave
        # its directory with nothing in the index pointing at it: the next run
        # would mint a new id and redo separation and recognition, while a
        # perfectly good ASR result sat in a folder nothing could find again.
        self._record_run(plan, state="running")
        status: int | None = None
        try:
            status = self.run_in_runtime(PIPELINE_MODULE, plan.arguments)
        finally:
            # Reached on Ctrl-C too, which is the case worth being careful
            # about: `interrupted` is what a rerun offers to continue, and
            # it is exactly what happened. Leaving `running` behind would make
            # this task unmatchable until something cleared the mark.
            self._archive_records(plan)
            self._record_run(
                plan,
                state=(
                    "interrupted"
                    if status is None
                    else "completed"
                    if status == 0
                    else "failed"
                ),
            )
        return status

    # -- task directories -----------------------------------------------

    @contextmanager
    def _claimed_run(
        self, arguments: list[str]
    ) -> "Iterator[_RunPlan | None]":
        """Choose and exclusively own the task id used by this run.

        A global "something is active" lock cannot identify which task owns a
        ``running`` entry, and it is intentionally best-effort so unrelated
        tasks can still start.  Each planned task therefore has its own
        mandatory lock.  A busy candidate is skipped and gets a new task id;
        a crashed ``running`` entry is reusable only when its durable sidecar
        exists and can actually be acquired.
        """

        start_fresh = False
        while True:
            entries = (
                []
                if start_fresh
                else task_index.read(
                    self._index_path(), self.paths.tasks
                )
            )
            plan = self._plan_run(
                arguments, entries=entries, include_running=True
            )
            if plan is None:
                yield None
                return

            lock_path = task_lock_path(self.paths.tasks, plan.task_id)
            matched_running = (
                plan.matched is not None
                and plan.matched.get("state") == "running"
            )
            # Old versions wrote ``running`` without a task-specific lock.
            # Treating an absent sidecar as a crashed owner would recreate the
            # original ambiguity, so leave that entry alone and start fresh.
            if matched_running and not lock_path.is_file():
                start_fresh = True
                continue

            stack = ExitStack()
            try:
                # Fixed order, task id then workspace, so two writers of the
                # index can never wait on each other's second lock. The
                # workspace lock matters when a new task id reuses an older
                # task's output directory.
                stack.enter_context(
                    holding_lock(
                        lock_path,
                        timeout=0,
                        lease=lease_record(plan.task_id, "cli"),
                    )
                )
                stack.enter_context(
                    holding_lock(
                        task_workspace_lock_path(
                            self.paths.tasks, plan.output
                        ),
                        timeout=0,
                    )
                )
            except (OSError, LockUnavailable):
                stack.close()
                if plan.matched is not None:
                    start_fresh = True
                    continue
                raise LockUnavailable(
                    f"Could not claim new task {plan.task_id}"
                )
            try:
                if plan.matched is not None:
                    self._announce_continuation(plan)
                yield plan
            finally:
                stack.close()
            return

    @contextmanager
    def _announced_as_running(self) -> "Iterator[None]":
        """Publish this run, plus the legacy best-effort tree signal.

        The unique activity lease is mandatory and can represent any number of
        concurrent tasks. Its registration shares a stable user-data gate with
        relocation, closing the check-then-move window. `.active.lock` remains
        held when available so older consumers still see the historical signal.

        Only entering the legacy lock is guarded. Errors from the run body must
        propagate unchanged.
        """

        with ExitStack() as stack:
            stack.enter_context(holding_activity(self.paths.user_data))
            # A relocation that already owned the gate may have completed
            # while this run waited. Refresh every path-bearing service before
            # planning so the run cannot recreate the just-moved old tree.
            refreshed = load_app_paths(
                self.paths.root, data_root=self.paths.data_root
            )
            self.paths = refreshed
            self.resources.paths = refreshed
            self.runtime.paths = refreshed
            try:
                stack.enter_context(
                    holding_lock(active_lock_path(self.paths.tasks), timeout=5)
                )
            except (OSError, LockUnavailable):
                pass
            yield

    def _index_path(self) -> Path:
        return self.paths.user_data / "tasks.json"

    def _plan_run(
        self,
        arguments: list[str],
        *,
        entries: Sequence[dict] | None = None,
        include_running: bool = False,
    ) -> "_RunPlan | None":
        """Decide which task directory this run belongs to.

        Returns None when the command cannot be read confidently, and the run
        then behaves exactly as it did before task directories existed. The
        only thing asked of the caller is that the source come first, which is
        what `finesub --help` documents -- guessing which token is the input
        would mean knowing which of the pipeline's forty-odd flags take a
        value, a table that would go stale silently and name the wrong file.
        """

        if _runs_several(arguments):
            # A batch is not one task, and must not be given one task's `-o`:
            # the pipeline refuses an output that would name every item's
            # destination, so injecting one here made `finesub a.wav b.wav`
            # exit 2 outright. It was the `batch` subcommand's job until that
            # subcommand went away (2a78787) and nothing took it over.
            print(
                "Note: this runs several items, so each keeps its own outputs "
                "under out/ in the current directory rather than under tasks/.",
                file=sys.stderr,
            )
            return None
        if not arguments or arguments[0].startswith("-"):
            print(
                "Note: the source has to come first for FineSub to file this "
                "run under tasks/; writing to the working directory instead.",
                file=sys.stderr,
            )
            return None
        source = arguments[0]
        requested = _flag_value(arguments, "-o", "--output")
        name = _flag_value(arguments, "--name")
        if name and not requested:
            # The shell later injects -o, which makes the pipeline ignore
            # --name and used to bypass its bare-name validation. Reuse the
            # pipeline's canonical validator before planning or recording.
            from finesub.paths import resolve_name_output_path

            resolve_name_output_path(name)
        stage = _run_properties(arguments)["stage"]
        match = task_index.find_latest(
            (
                task_index.read(self._index_path(), self.paths.tasks)
                if entries is None
                else entries
            ),
            source=source,
            # `_claimed_run` asks to see running candidates only so it can
            # verify and acquire their task-specific sidecar. Merely including
            # one here never makes it safe to reuse.
            include_running=include_running,
        )
        stem = self._task_stem(arguments, source=source, match=match)
        task_id = (
            str(match["task_id"]) if match else task_output.new_task_id(stem)
        )
        if requested:
            # Left exactly as given, arguments included: the user named a
            # destination, and the run belongs there where they can watch it.
            plan = _RunPlan(
                task_id=task_id,
                source=source,
                stage=stage,
                arguments=list(arguments),
                output=Path(requested).expanduser().resolve(),
                recorded_name="",
                matched=match,
            )
        else:
            output = task_output.resolve_task_output(
                self.paths.tasks, task_id, stem=stem
            )
            plan = _RunPlan(
                task_id=task_id,
                source=source,
                stage=stage,
                arguments=[*arguments, "-o", str(output)],
                output=output,
                recorded_name=name or "",
                matched=match,
            )
        return plan

    @staticmethod
    def _announce_continuation(plan: "_RunPlan") -> None:
        """Say what continuing this task will actually save, if anything.

        Filing under an existing task and reusing its work are different
        things: `-o` pointing somewhere new starts from an empty directory, and
        "Continuing task ..." would promise a rerun that skips the expensive
        stages when it is about to redo every one of them.
        """

        stem = plan.output.with_suffix("")
        resumable = any(
            stem.with_name(f"{stem.name}{suffix}").is_file()
            for suffix in artifacts.RECORD_SUFFIXES
        )
        if resumable:
            print(
                f"Continuing task {plan.task_id}{_stale_note(plan.matched)}",
                file=sys.stderr,
            )
        else:
            print(
                f"Filing under task {plan.task_id}; nothing to reuse in "
                f"{plan.output.parent}, so this run starts over.",
                file=sys.stderr,
            )

    @staticmethod
    def _task_stem(
        arguments: Sequence[str], *, source: str, match: dict | None
    ) -> str:
        """What this run's files are called inside the task directory.

        A continued task keeps the name its artifacts already have. Deriving it
        again from the command line would let `--name` rename the run's files
        while it reuses the directory: the pipeline would find no
        `<new-stem>-stable.json`, redo separation and recognition in full, and
        leave two parallel sets of artifacts in one folder -- all while the
        shell claimed to be continuing.
        """

        recorded = (match or {}).get("request")
        previous = recorded.get("output") if isinstance(recorded, dict) else None
        if isinstance(previous, str) and previous:
            return Path(previous).stem
        return task_output.task_stem(
            name=_flag_value(arguments, "--name") or "", source=source
        )

    @staticmethod
    def _recorded_request(plan: "_RunPlan") -> dict[str, object]:
        """The CLI settings this run was given, for a later reader.

        Two fields are always written because something reads them back: ``input`` (``task_index``'s
        ``_same_source`` recognises a source by it) and ``output`` (a continued task keeps its file names by it,
        ``_task_stem``; ``task_index`` maps its path when the tasks root moves). ``resolved_switches`` points
        at the correction task's ``resolved-switches.json``, what the run really resolved its LLM switches to
        (absent when the run never reached the correction task).

        Every other field is written only when given on the command line, as typed (a value the flag would
        refuse is left out): an unset setting is the pipeline's or the active LLM preset's to fill, which this
        package cannot read (it may not import the main package), so a mirrored default would record a value
        the run may not have used. Filling them all in was for the retired 0.4.x desktop's retries (owner
        2026-09-30: look after downstream readers, not the retired desktop's).
        """

        arguments = plan.arguments
        extra_info = (_flag_value(arguments, "--extra-info") or "").strip()
        extra_info_file = _flag_value(arguments, "--extra-info-file")
        if extra_info_file:
            try:
                file_info = (
                    Path(extra_info_file)
                    .expanduser()
                    .read_text(encoding="utf-8")
                    .strip()
                )
            except (OSError, UnicodeError, ValueError):
                file_info = ""
            extra_info = "\n".join(
                part for part in (extra_info, file_info) if part
            )
        artifact_dir = _flag_value(arguments, "--task-artifact-dir")
        resolved_switches = (
            Path(artifact_dir).expanduser().resolve()
            if artifact_dir
            else artifacts.artifact_directory(plan.output)
        ) / artifacts.RESOLVED_SWITCHES_FILENAME
        given = (
            ("name", plan.recorded_name),
            ("stage", _flag_value(arguments, "--stage")),
            ("model_name", _flag_value(arguments, "--model")),
            ("device", _choice_flag(arguments, "--device", ("cuda", "cpu", "xpu"), any_case=True)),
            ("language", _flag_value(arguments, "--language")),
            ("gpu_tier", _gpu_tier_flag(arguments)),
            ("word", _boolean_flag(arguments, enabled=("--word", "-w"), disabled=("--no-word",))),
            ("asr_stabilize_profile",
             _integer_choice_flag(arguments, "--asr-stabilize-profile", (-1, 0, 1, 2))),
            ("split_length_scale",
             _number_flag(arguments, "--split-length-scale", minimum=0.6, maximum=1.6)),
            ("llm_media", _flag_value(arguments, "--llm-media")),
            ("llm_retrieval", _flag_value(arguments, "--llm-retrieval")),
            ("llm_difficulty", _flag_value(arguments, "--llm-difficulty")),
            ("llm_continuity", _flag_value(arguments, "--llm-continuity")),
            ("knowledge", _flag_value(arguments, "--knowledge")),
            ("llm_parallel_windows", _int_or_raw(_flag_value(arguments, "--llm-parallel-windows"))),
            ("llm_preset", _flag_value(arguments, "--llm-preset")),
            ("llm_fast", _choice_flag(arguments, "--llm-fast", ("auto", "on", "off"))),
            ("llm_output_scale", _number_flag(arguments, "--llm-output-scale", strictly_positive=True)),
            ("extra_info", extra_info),
            ("extra_style", _flag_value(arguments, "--extra-style")),
            ("postprocess_profile",
             _integer_choice_flag(arguments, "--postprocess-profile", (-1, 0, 1, 2, 3, 4))),
        )
        return {
            "input": task_index.canonical_source(plan.source),
            "output": str(plan.output),
            "resolved_switches": str(resolved_switches),
            **{key: value for key, value in given if value is not None and value != ""},
        }

    def _record_run(self, plan: "_RunPlan", *, state: str) -> None:
        """File this run in the shared task index.

        Never fatal: a record we could not save must not change what actually
        happened.

        The request is what ``_recorded_request`` describes: the source and
        output, a pointer to what the run resolved its LLM switches to, and
        every other setting only when given on the command line.
        """

        now = time.time()
        try:
            request = self._recorded_request(plan)
            task_index.merge_write(
                self._index_path(),
                [
                    {
                        "task_id": plan.task_id,
                        "state": state,
                        "request": request,
                        # The subtitle this stage delivers, once it exists.
                        # Named rather than assumed: `-o` names the *final*
                        # SRT, and every earlier stage delivers a sibling.
                        "outputs": self._delivered_outputs(plan),
                        # A continued task was created when it was created;
                        # resetting it would make a three-week-old run sort
                        # and read as new every time it is picked up again.
                        "created_at": (plan.matched or {}).get("created_at", now),
                        "updated_at": now,
                    }
                ],
                self.paths.tasks,
            )
        except Exception as error:  # A record must not change the outcome.
            print(f"Could not record this task ({error}).", file=sys.stderr)

    @staticmethod
    def _delivered_outputs(plan: "_RunPlan") -> dict[str, str]:
        """Every subtitle this run left behind, for the history entry.

        Filed under the index's three subtitle keys (`RECORD_SUFFIXES`);
        anything else is a path a reader can see and still not offer to open.

        All of them, not just the stage that was asked for: a `final-srt` run
        that died in translation still wrote a usable `-raw.srt`, and recording
        only the stage requested would leave that entry with no output at all
        -- the one case where being able to open what did get made matters
        most. Existence decides, which is also why the exit status is not
        consulted here.
        """

        produced: dict[str, str] = {}
        for stage, key in artifacts.DELIVERABLE_KEY_BY_STAGE.items():
            path = artifacts.deliverable(plan.output, stage)
            if path is not None and path.is_file():
                produced[key] = str(path)
        return produced

    def _archive_records(self, plan: "_RunPlan") -> None:
        """Keep a copy of what a later run would need, in the task directory.

        Only for runs that happened somewhere else -- a run in its own task
        directory already has them there. The two files are the ASR result and
        the correction records: small, and the only things a rerun cannot
        reproduce without redoing the expensive half or spending API quota.
        Everything else is left in the user's folder untouched, because it is
        their folder.

        Attempted whatever the run's exit status was: a failure after the ASR
        stage is exactly when having the result recorded matters. Never fatal
        -- a copy we could not make must not change what happened.
        """

        task_directory = self.paths.tasks / plan.task_id
        if plan.output.parent == task_directory:
            return
        if any(path.is_file() for path in artifacts.removable_artifacts(
            task_directory / plan.output.name
        )):
            # That directory is some earlier run's own workspace, not a record
            # store. Dropping this run's `-stable.json` in would leave it
            # holding an `-aligned.json` and a `-stable.json` produced by
            # different settings, and a later rerun there would skip to the
            # newer one while everything around it described the older.
            return
        stem = plan.output.with_suffix("")
        for suffix in artifacts.RECORD_SUFFIXES:
            produced = stem.with_name(f"{stem.name}{suffix}")
            if not produced.is_file():
                continue
            destination = task_directory / produced.name
            # Written aside and renamed into place. A copy interrupted half way
            # -- the process killed, the disk full -- would otherwise leave a
            # truncated `-stable.json` under its final name, and the pipeline
            # skips a stage on the *existence* of its output: the next run
            # would take that file for a finished ASR result, skip recognition,
            # and fail parsing it instead.
            partial = destination.with_name(f".{destination.name}.part")
            try:
                task_directory.mkdir(parents=True, exist_ok=True)
                shutil.copy2(produced, partial)
                replace_path(partial, destination, budget=RECORD_REPLACE)
            except OSError as error:
                # Best effort in its own right: whatever stopped the copy --
                # a full disk, a permission, a directory that went away -- can
                # stop the cleanup too, and an exception escaping here would
                # skip the run's final record and turn a finished pipeline into
                # a crash. Archiving must never change what happened.
                try:
                    partial.unlink(missing_ok=True)
                except OSError:
                    pass
                print(
                    f"Could not record {produced.name} ({error}).",
                    file=sys.stderr,
                )

    def run_in_runtime(self, module: str, arguments: Sequence[str]) -> int:
        arguments = list(arguments)
        # Only a transcription holds an activity lease, and only it is worth a
        # quick check up front: the other commands finish in seconds.
        self.ensure_ready(transcription=module == PIPELINE_MODULE)
        self._ensure_capabilities(arguments)
        self._prefer_capabilities(arguments)
        fetching_a_glossary = module == KNOWLEDGE_MODULE and _fetches_a_glossary(arguments)
        # A glossary fetch installs the add-on once it succeeds; mending it first too would try twice.
        addon_python_path = self._keep_addons_current(mend=not fetching_a_glossary)
        context = self.runtime.worker_context(
            ffmpeg_bin=self.tool_directory("ffmpeg", "ffmpeg.exe"),
            extra_env={
                **shared_environment_overrides(self.paths),
                SHELL_VERSION_ENV: self.version,
                **token_counter_overrides(
                    lambda: self.tool_file("tokcount", "tokcount.exe")
                ),
            },
            extra_path_dirs=self._git_path_dirs(),
            extra_python_path=[*self._yt_dlp_python_path(), *addon_python_path],
        )
        environment = os.environ.copy()
        environment.update(context.environment)
        # The shell keeps the user's working directory: relative input/output
        # paths belong to the caller. Its *contents* are not trusted, though:
        # `python -m` puts the working directory first on sys.path, so a
        # `finesub/` or `json.py` sitting in a downloaded media folder would run
        # instead of the installed code. `PYTHONSAFEPATH` keeps it off (3.11+;
        # the runtime is 3.12) for this interpreter and every Python it starts
        # in turn -- the model download child, multiprocessing workers -- which
        # `-P` on this command line alone would not reach. The other variable
        # stops Windows from finding `ffmpeg.exe` or `node.exe` there before PATH.
        environment["PYTHONSAFEPATH"] = "1"
        environment["NoDefaultCurrentDirectoryInExePath"] = "1"
        process = subprocess.Popen(
            [str(context.python_executable), "-m", module, *arguments],
            env=environment,
        )
        status, interrupted = _wait_through_interrupts(process)
        # A run that finished everything anyway is a completed run.
        if interrupted and status != 0:
            raise RunInterrupted(status)
        if status == 0 and fetching_a_glossary:
            self._ensure_addon(addons.KB_PHONETIC)
        return status

    # -- provisioning ---------------------------------------------------

    def ensure_ready(
        self,
        *,
        explicit: bool = False,
        transcription: bool = False,
        runtime: bool = True,
    ) -> bool:
        """Provision what is missing, and keep the runtime matching its lock.

        ``explicit`` is a user asking for it (`finesub setup`): rebuilding then
        does not wait on `[runtime] auto_repair`, and the quick check always
        runs. ``transcription`` is a run that holds an activity lease, and whose
        start `[runtime] integrity_check` may precede with a quick check.
        ``runtime=False`` stops after the tools, for callers that rebuild the
        runtime themselves.

        False when the runtime disagrees with its lock and was left that way
        (rebuilding off, refused or failed) but a run may still go ahead.
        """

        if os.name != "nt":
            raise SystemExit(_unsupported_platform_message())
        # Asked before anything is stored, so the answer decides where the
        # first download lands rather than where the next one would.
        self.settle_big_data_location()
        # Before anything is stored, not while resolving: that is what keeps the
        # recorded location describing a directory that exists and that we put
        # data in, and it leaves a user who moved their store room to
        # re-register it before we start downloading a second copy.
        ensure_store(self.paths, log=_print_log)
        self._ensure_resource("ffmpeg", "every run decodes media")
        if not runtime:
            return True
        return self._ensure_runtime(explicit=explicit, transcription=transcription)

    def _ensure_runtime(self, *, explicit: bool, transcription: bool) -> bool:
        """The runtime half of `ensure_ready`; platform-independent to test."""

        condition = self.runtime.condition()
        if condition != "ready":
            return self._replace_runtime(
                condition, explicit=explicit, holds_lease=transcription, fatal=True
            )
        if self.runtime.development_python is not None:
            return True
        if not explicit and not (
            transcription
            and runtime_health.should_check_before_run(
                self._runtime_settings().integrity_check,
                self.runtime.runtime_root,
                self.version,
            )
        ):
            return True
        report = self.runtime.check()
        if report is None or not report.mismatched:
            return True
        return self._replace_runtime(
            "mismatched",
            report=report,
            explicit=explicit,
            holds_lease=transcription,
            fatal=False,
        )

    def _runtime_settings(self) -> runtime_health.RuntimeSettings:
        if self._runtime_settings_cache is None:
            settings = runtime_health.read_runtime_settings(self.paths.user_data)
            for problem in settings.problems:
                print(f"Warning: {problem}", file=sys.stderr)
            self._runtime_settings_cache = settings
        return self._runtime_settings_cache

    def _replace_runtime(
        self,
        reason: str,
        *,
        report: runtime_health.RuntimeReport | None = None,
        explicit: bool,
        holds_lease: bool,
        fatal: bool,
        after_failure: bool = False,
    ) -> bool:
        """Rebuild the runtime from the lock, or say why it was not rebuilt.

        The runtime belongs to FineSub: anything that disagrees with the lock is
        rebuilt, after saying what the rebuild takes away. `[runtime]
        auto_repair = false` hands that decision to whoever manages the runtime
        themselves -- except for a first install, where nothing can be lost.

        ``fatal`` is for an instant-tier failure: the runtime lacks something
        every command needs, so a command left to start would only die at an
        import with an unhelpful message. Otherwise the old runtime is intact
        and the run may go ahead; the return value says whether it was rebuilt.
        """

        if reason == "absent" or self.runtime.development_python is not None:
            print(
                "Setting up the FineSub AI runtime "
                "(the first run downloads several GB).",
                file=sys.stderr,
            )
            self.runtime.install(stage=_print_stage, log=_print_log)
            return True
        if report is None:
            report = self.runtime.check()
        if reason == "outdated":
            why = "运行环境是按另一份依赖锁装的（FineSub 升级了，或版本标记被删了）"
        elif reason == "damaged":
            why = f"运行环境不完整：{self.runtime.health_detail()}"
        else:
            why = "运行环境与锁不一致：" + "；".join(
                report.problems() if report is not None else []
            )
        why = why.rstrip("。")
        if not explicit and not self._runtime_settings().auto_repair:
            print(
                f"Warning: {why}。自动重建已关闭（[runtime] auto_repair = false）；"
                f"要重建请运行：{runtime_health.repair_command()}",
                file=sys.stderr,
            )
            if fatal:
                raise SystemExit(1)
            return False
        # Before announcing anything: "rebuilding..." followed by "cannot
        # rebuild" is two messages that contradict each other.
        if self._in_use(holds_lease=holds_lease, why=why):
            if fatal:
                raise SystemExit(1)
            return False
        lines = [f"{why}。正在按锁重建运行环境（几分钟，通常不用重新下载）。"]
        # An upgrade makes every upgraded dependency look "different" from the
        # new lock; that is the upgrade, not something the user will lose.
        lines += self._loss_lines(report, include_versions=reason != "outdated")
        if after_failure:
            lines.append("重建完成后请重新运行这次任务。")
        print("\n".join(lines), file=sys.stderr)
        if self._rebuild(holds_lease=holds_lease):
            return True
        if fatal:
            raise SystemExit(1)
        return False

    def _in_use(self, *, holds_lease: bool, why: str = "") -> bool:
        """Whether another run holds the runtime; says so, naming who it can."""

        try:
            self.runtime.refuse_if_in_use(holds_lease=holds_lease)
        except RuntimeInUse as error:
            note = self._busy_note()
            prefix = f"{why}。" if why else ""
            print(
                f"Warning: {prefix}{error}" + (f"（{note}）" if note else ""),
                file=sys.stderr,
            )
            return True
        return False

    def _rebuild(self, *, holds_lease: bool, verify_hashes: bool = False) -> bool:
        """Replace the runtime; on refusal or failure say why and keep the old one.

        Every failure the install can end in -- another run holding the runtime,
        a tree that still fails its check, uv exiting non-zero, a full disk --
        leaves the previous runtime in place, so it is reported, not raised: a
        run the old runtime can still serve should not die of a traceback.
        """

        try:
            self.runtime.install(
                stage=_print_stage,
                log=_print_log,
                force=True,
                verify_hashes=verify_hashes,
                holds_lease=holds_lease,
            )
        except RuntimeInUse as error:
            note = self._busy_note()
            print(f"Warning: {error}" + (f"（{note}）" if note else ""), file=sys.stderr)
            return False
        except FileNotFoundError as error:
            # `install()` raises this up front for a missing uv: FineSub's own
            # install is incomplete, and trying again later will not help.
            print(
                f"Warning: 重建运行环境需要的文件不在（{error}），原来的运行环境保持不变。"
                "FineSub 自身的安装可能不完整，请重新安装 finesub。",
                file=sys.stderr,
            )
            return False
        except (RuntimeError, subprocess.CalledProcessError, OSError) as error:
            print(
                f"Warning: 重建运行环境没有成功，原来的运行环境保持不变：{error}\n"
                f"稍后可以再试：{runtime_health.repair_command()}",
                file=sys.stderr,
            )
            return False
        return True

    def _loss_lines(
        self, report: runtime_health.RuntimeReport | None, *, include_versions: bool
    ) -> list[str]:
        if report is None:
            return []
        lines: list[str] = []
        losses = report.losses(include_versions=include_versions)
        if losses:
            lines.append(
                "重建会去掉直接装进运行环境的改动：" + "、".join(losses)
                + "。需要额外的包请放在运行环境之外，用 FINESUB_EXTRA_PYTHONPATH 指过去。"
            )
        if report.missing_files:
            lines.append(
                "文件缺失多半是杀毒软件隔离了它们：请把 "
                f"{self.paths.runtime} 与 {self.paths.cache} 加进白名单，否则重建时还会再被隔离。"
            )
        return lines

    def _ensure_resource(self, resource_id: str, reason: str) -> None:
        if self._system_tool(resource_id) is not None:
            return
        self.resources.follow_upstream(resource_id)
        status = self.resources.status(resource_id)
        if status.state == "ready":
            self.resources.prune_other_versions(resource_id)
            return
        print(
            f"{resource_id} {status.installed_version} is being updated to {status.version}."
            if status.usable
            else f"{resource_id} is missing ({reason}); downloading it now.",
            file=sys.stderr,
        )
        try:
            self.resources.install(resource_id, _print_progress, stage=_print_stage)
        except Exception as error:
            if not status.usable:
                raise
            print(
                f"\nWarning: {resource_id} could not be updated ({error}); this run uses {status.installed_version}.",
                file=sys.stderr,
            )
        print(file=sys.stderr)

    def _ensure_capabilities(self, arguments: Sequence[str]) -> None:
        """Install the tools this particular command turns out to need."""

        for resource_id in capabilities_from_arguments(list(arguments)):
            self._ensure_resource(resource_id, _CAPABILITY_REASONS[resource_id])

    def _prefer_capabilities(self, arguments: Sequence[str]) -> None:
        """Fetch what this command would benefit from, without depending on it.

        Every failure here is survivable by construction -- the pipeline has a
        fallback for each of these -- so a dead mirror or a full disk must end
        in the run starting anyway, one tier slower.
        """

        for resource_id in preferred_capabilities_from_arguments(list(arguments)):
            if self._system_tool(resource_id) is not None:
                continue
            status = self.resources.status(resource_id)
            if status.state == "ready":
                self.resources.prune_other_versions(resource_id)
            if status.usable:
                continue
            print(
                f"{resource_id} is missing "
                f"({_CAPABILITY_REASONS[resource_id]}); downloading it now.",
                file=sys.stderr,
            )
            try:
                self.resources.install(
                    resource_id, _print_progress, stage=_print_stage
                )
            except Exception as error:  # Optional by definition; never fatal.
                print(
                    f"{resource_id} could not be installed ({error}); "
                    "continuing without it. If this machine cannot reach "
                    "GitHub directly, it may need a proxy; the next run "
                    "tries again.",
                    file=sys.stderr,
                )
            print(file=sys.stderr)

    # -- managed tools --------------------------------------------------

    def _system_tool(self, resource_id: str):
        """`system_tool`, asked at most once per resource per command."""

        if resource_id not in self._system_tools:
            self._system_tools[resource_id] = system_tool(resource_id)
        return self._system_tools[resource_id]

    def tool_directory(self, resource_id: str, filename: str):
        """Directory to put on PATH, preferring a system copy."""

        found = self._system_tool(resource_id)
        if found is not None:
            return found.directory
        active = self.resources.active_file(resource_id, filename)
        return active.parent if active is not None else None

    def tool_file(self, resource_id: str, filename: str) -> Path | None:
        """The executable itself, for tools we name rather than put on PATH.

        `filename` describes the managed copy; a system one is taken as found,
        since the machine may well have named it something else.
        """

        found = self._system_tool(resource_id)
        if found is not None:
            return found.path
        return self.resources.active_file(resource_id, filename)

    def _git_path_dirs(self) -> list:
        # A system git is already on PATH; only a managed one needs injecting.
        if self._system_tool("git") is not None:
            return []
        directory = self.tool_directory("git", "git.exe")
        return [directory] if directory is not None else []

    def _ensure_addon(self, addon: addons.Addon) -> None:
        """Install ``addon`` unless it is there already; a failure is a warning, never the command's failure."""

        if self.runtime.development_python is not None or addons.state(self.paths, addon) == "ready":
            return
        print(
            f"{addon.purpose}要读音库 {addon.id}（下载{addon.download_size}，装好{addon.installed_size}，"
            "只装一次，放在运行环境旁边）；正在安装。",
            file=sys.stderr,
        )
        if self._install_addon(addon):
            print(f"{addon.id} 装好了。", file=sys.stderr)

    def _keep_addons_current(self, *, mend: bool = True) -> list:
        """Reinstall an add-on someone installed once that no longer matches its lock or lost files, and return the
        import roots of the `ready` ones for the worker's PYTHONPATH.

        Installed once means chosen: the same answer as the runtime's own repair, under the same
        `[runtime] auto_repair`. Until it is current it stays off the worker's path. ``mend`` False: the command
        installs it itself afterwards (`glossary fetch`). A checkout runs on the developer's own Python, where an
        extra is `pip install -e ".[kb-phonetic]"`: nothing here.
        """

        if self.runtime.development_python is not None:
            return []
        ready = []
        for addon in addons.ADDONS:
            state = addons.state(self.paths, addon)
            if state == "ready":
                ready.append(addons.root(self.paths, addon))
                continue
            if state == "absent" or not mend:
                continue
            why = "FineSub 升级后它的依赖变了" if state == "outdated" else "它的文件缺失或与安装时不同"
            if not self._runtime_settings().auto_repair:
                print(
                    f"Warning: 读音库 {addon.id}：{why}，这次不用它（{addon.purpose}只有原样写出的候选）。"
                    f"自动重装已关闭（[runtime] auto_repair = false）；要重装请重跑 {_ADDON_RETRY}。",
                    file=sys.stderr,
                )
                continue
            print(f"读音库 {addon.id}：{why}，正在重装（下载{addon.download_size}）。", file=sys.stderr)
            if self._install_addon(addon):
                ready.append(addons.root(self.paths, addon))
        return ready

    def _install_addon(self, addon: addons.Addon) -> bool:
        try:
            addons.install(self.runtime, addon, log=_print_log)
        except (RuntimeError, subprocess.CalledProcessError, OSError) as error:
            print(
                f"Warning: 读音库 {addon.id} 没装上：{error}\n"
                f"{addon.purpose}这次只有原样写出的候选，没有读音相近的；联网后重跑 {_ADDON_RETRY} 再装。",
                file=sys.stderr,
            )
            return False
        return True

    def _yt_dlp_python_path(self) -> list:
        # Imported, not executed, so it joins PYTHONPATH rather than PATH.
        directory = self.resources.active_path("yt-dlp")
        return [] if directory is None else [directory]

    def _addon_report(self, addon: addons.Addon) -> str:
        if self.runtime.development_python is not None:
            return f'n/a (source checkout: pip install -e ".[{addon.id}]")'
        return f"{addons.state(self.paths, addon)} (installed on demand: {_ADDON_RETRY})"

    def _tool_state(self, resource_id: str) -> str:
        if self._system_tool(resource_id) is not None:
            return "ready"
        return self.resources.status(resource_id).state

    def _tool_report(self, resource_id: str, note: str) -> str:
        found = self._system_tool(resource_id)
        if found is not None:
            return f"ready (system: {found.path})"
        state = self.resources.status(resource_id).state
        return f"{state} ({note})" if note else state


def resource_specs(manifest: dict, *, exclude: Sequence[str] = ()):
    """Resource specs from a runtime manifest, minus the ones a front end owns."""

    from finesub_bootstrap.models import ResourceSpec

    return [
        ResourceSpec.model_validate(resource)
        for resource in manifest["resources"]
        if resource["id"] not in exclude
    ]


def _safe_host(url: str) -> str:
    """Scheme and host, for a diagnostic that gets pasted into issues.

    These addresses can be overridden per machine, and an override may carry
    credentials -- `https://user:token@host/simple` is an ordinary way to point
    at a private index. `doctor` output ends up in bug reports and screen
    shares, so it never carries userinfo, path, query or fragment.
    """

    if not url:
        return ""
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(url)
    except ValueError:
        return "(unparsable)"
    if not parts.hostname:
        return "(unparsable)"
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{parts.hostname}{port}"


def _is_within(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
    except ValueError:
        return False
    return True


def _task_holder(lock_path: Path, record: dict | None) -> str:
    """One held task, as a support request would need to quote it."""

    task_id = str((record or {}).get("task_id") or "")
    # Without a lease the id cannot be recovered -- the file name is its hash
    # -- so the hash prefix is what identifies this entry to a human.
    name = task_id or f"(未署名 {lock_path.stem[len('.task-'):][:8]})"
    return f"{name}  {describe_lease(record) or '另一个进程'}"


def _relocated_note(paths: AppPaths) -> str:
    return "" if paths.big_data == paths.root else "  (relocated)"


def _directory_size(directory: Path) -> str:
    if not directory.is_dir():
        return "(not created yet)"
    total = 0
    for current, _directories, names in os.walk(directory):
        for name in names:
            try:
                total += os.stat(os.path.join(current, name)).st_size
            except OSError:
                continue
    return f"{total / 2**30:.1f} GB" if total >= 2**30 else f"{total // 2**20} MB"


def _print_progress(progress) -> None:
    if progress.total <= 0:
        return
    percent = progress.downloaded * 100 // progress.total
    print(
        f"\r  {percent:3d}% ({progress.downloaded // 2**20} / "
        f"{progress.total // 2**20} MiB)",
        end="",
        file=sys.stderr,
        flush=True,
    )


#: How a user (re)installs the kb-phonetic add-on: the command that installs it in the first place.
_ADDON_RETRY = "`finesub knowledge glossary fetch <游戏>`"


def _fetches_a_glossary(arguments: Sequence[str]) -> bool:
    """Whether a `finesub knowledge` command line is `glossary fetch`: its first two positional words, after the one
    option that may come before them (`--root <dir>` / `--root=<dir>`). Asking for its help fetches nothing."""

    rest = list(arguments)
    if rest[:1] == ["--root"]:
        rest = rest[2:]
    elif rest[:1] and rest[0].startswith("--root="):
        rest = rest[1:]
    return rest[:2] == ["glossary", "fetch"] and not {"-h", "--help"} & set(rest)


def _print_stage(_key: str, message: str) -> None:
    print(f"\n{message}", file=sys.stderr, flush=True)


def _print_log(line: str) -> None:
    print(f"  {line}", file=sys.stderr, flush=True)
