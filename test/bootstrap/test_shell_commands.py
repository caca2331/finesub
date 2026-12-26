"""The command table is the single truth about what `finesub` can do.

Dispatch and help used to be independent lists -- an if-chain in the shell
and a hand-written USAGE string in the front end. They drifted exactly the way
that arrangement always drifts: the published CLI never mentioned `agent-task`.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

from finesub_bootstrap import shell as shell_module
from finesub_bootstrap.shell import (
    AGENT_CLEANUP_MODULE,
    COMMANDS,
    PIPELINE_MODULE,
    Shell,
    run_arguments_problem,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

#: Help lines that are not commands: the default branch (anything that is not a
#: subcommand runs the pipeline) has no name to dispatch on, so it takes part in
#: neither the table nor the comparison below.
NON_COMMAND_INVOCATIONS = {"<input>"}


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _advertised(help_text: str) -> set[str]:
    found = set(re.findall(r"^  finesub (\S+)", help_text, flags=re.MULTILINE))
    return found - NON_COMMAND_INVOCATIONS


def _expected() -> set[str]:
    return {command.name for command in COMMANDS}


def test_every_command_in_the_table_can_actually_be_dispatched() -> None:
    for command in COMMANDS:
        assert bool(command.method) != bool(command.runtime_module), (
            f"{command.name}: exactly one of method/runtime_module"
        )
        if command.method:
            assert callable(getattr(Shell, command.method, None)), (
                f"{command.name} names a handler `Shell` does not have"
            )
        if command.runtime_module:
            # A moved module leaves this string pointing at nothing, and
            # nothing fails until a user runs the command. `find_spec` answers
            # without executing the module, so naming a heavy module here
            # costs no torch import.
            assert importlib.util.find_spec(command.runtime_module) is not None, (
                f"{command.name} runs `python -m {command.runtime_module}`, "
                "which is not an importable module"
            )
        assert command.help, f"{command.name} is dispatched but never advertised"

    # `agent-clean` dispatches to a method that shells out instead of naming a
    # `runtime_module`, so it needs the same check by hand. So does the module
    # a bare `finesub <args...>` runs, which is not in the table at all.
    assert importlib.util.find_spec(AGENT_CLEANUP_MODULE) is not None
    assert importlib.util.find_spec(PIPELINE_MODULE) is not None


def test_the_published_cli_advertises_the_table_and_nothing_else() -> None:
    module = _load(
        REPOSITORY_ROOT / "cli" / "src" / "finesub_cli" / "main.py",
        "finesub_cli_main_under_test",
    )

    assert _advertised(module.usage()) == _expected() | {"--version"}  # answered by the CLI itself


def test_the_knowledge_commands_forward_their_module_and_arguments(monkeypatch) -> None:
    """The three knowledge entries are pure forwards, so what matters is that
    each reaches the right module with its arguments intact.

    `test_every_command_in_the_table_can_actually_be_dispatched` proves the
    modules exist; it cannot see a table row wired to the wrong one, and these
    three differ only by a suffix (`finesub.llm.knowledge` vs `.update` vs
    `.share`) -- the shape most likely to be copy-pasted wrong.

    ⚠ It goes through `dispatch`, not through `run_in_runtime` directly.
    Calling the stub itself would assert that the stub records what it was
    handed -- true of any stub, and blind to the two things that can actually
    break: the word not reaching the table at all (it falls through to the
    pipeline), and the subcommand being consumed instead of forwarded.
    """

    forwarded: list[tuple[str, list[str]]] = []
    shell = Shell.__new__(Shell)
    # `dispatch` applies pending migrations before anything else; neither that
    # nor the paths it needs is what this test is about.
    shell.paths = None
    monkeypatch.setattr(
        Shell,
        "run_in_runtime",
        lambda _self, module, arguments: (
            forwarded.append((module, list(arguments))) or 0
        ),
    )
    monkeypatch.setattr(shell_module, "apply_pending", lambda *a, **kw: None)
    monkeypatch.setattr(
        Shell,
        "run_pipeline",
        lambda _self, arguments: pytest.fail(f"not dispatched: {arguments}"),
    )

    invocations = [
        ["knowledge", "show", "星野灯"],
        ["knowledge", "report", "--subject", "某字幕组"],
        ["knowledge-update", "out/x/x.srt", "--refined-srt", "mine.srt"],
        ["knowledge-share", "pull", "--remote", "u"],
    ]
    for arguments in invocations:
        assert shell.dispatch(arguments) == 0

    assert forwarded == [
        ("finesub.llm.knowledge", ["show", "星野灯"]),
        ("finesub.llm.knowledge", ["report", "--subject", "某字幕组"]),
        ("finesub.llm.knowledge.update", ["out/x/x.srt", "--refined-srt", "mine.srt"]),
        ("finesub.llm.knowledge.share", ["pull", "--remote", "u"]),
    ]


def test_the_launchers_options_are_the_parsers_own() -> None:
    from finesub.pipeline import build_parser
    from finesub_bootstrap.run_options import RUN_OPTIONS

    # One missing refuses a valid command; one too many lets a typo download the runtime first.
    assert RUN_OPTIONS == set(build_parser()._option_string_actions)


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        (["a.wav", "--modle", "x"], "是不是 --model？"),
        (["--verison"], "没有 --verison 这个选项"),
        (["a.wav", "-x"], "没有 -x 这个选项"),
        (["--ass"], "没有给要转写的文件或网址"),
        (["a.wav", "--model=x", "--no-ass", "-o", "b.srt"], ""),
        (["a.wav", "-ob.srt", "--lang", "ja"], ""),  # argparse takes both forms
        (["--manifest", "tasks.jsonl"], ""),
        (["--resume-batch"], ""),
        (["--resume"], ""),
        (["a.wav", "--extra-info", "--- 片名 ---", "--gap", "-5"], ""),
        (["--", "--odd name.wav"], ""),
        (["a.wav", "--help"], ""),
    ],
)
def test_a_command_line_that_is_no_run_is_named_before_anything_is_touched(arguments, problem) -> None:
    found = run_arguments_problem(arguments)
    assert (problem in found) if problem else found == ""


def test_an_unknown_option_stops_before_the_data_directory(monkeypatch, capsys) -> None:
    monkeypatch.setattr(shell_module, "apply_pending", lambda *a, **k: pytest.fail("touched the data directory"))
    assert object.__new__(Shell).dispatch(["--verison"]) == 2
    assert "--verison" in capsys.readouterr().err
