"""`finesub telemetry status|on|off|show|send|reset-id` (from a checkout: `python -m finesub.telemetry ...`).

Runs on the installed shell's own interpreter (`Shell.telemetry`), so it works
with no managed runtime and never triggers one: standard library, `httpx`,
`finesub.paths` and `finesub.settings` only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

from . import outbox, switch

_LABELS = {True: "on", False: "off"}


def _status_line(decision: switch.Decision) -> str:
    line = f"{_LABELS[decision.enabled]} ({decision.source})"
    if decision.enabled and decision.silenced:
        line += f", but nothing is written or sent under {decision.silenced}"
    return line


def _status(one_line: bool) -> int:
    root = switch.telemetry_dir()
    state = switch.State.load(root)
    decision = switch.decide(state)
    if one_line:
        print(_status_line(decision))
        return 0
    print(f"telemetry    {_status_line(decision)}")
    problem = switch.config_problem()
    if problem:
        print(f"             {problem}")
    print(f"install id   {state.install_id or '(not yet created)'}")
    print(f"directory    {root}")
    print(f"pending      {len(outbox.pending(root))} record(s)")
    print(f"last send    {state.last_send or 'never'}")
    return 0


def _unwritable(root: Path) -> int:
    print(
        f"could not write {root}; nothing changed. To switch telemetry off anyway, set the environment "
        "variable FINESUB_NO_TELEMETRY=1 or put `enabled = false` under [telemetry] in config.toml",
        file=sys.stderr,
    )
    return 1


def _switch(choice: str) -> int:
    root = switch.telemetry_dir()
    state = switch.State.load(root)
    state.choice = choice
    if not state.save():
        return _unwritable(root)
    decision = switch.decide(state)
    if decision.enabled != (choice == "on"):
        print(
            f"saved, but {decision.source} keeps telemetry {_LABELS[decision.enabled]}; "
            "change it there",
            file=sys.stderr,
        )
        return 1
    if choice == "off":
        removed = outbox.clear(root)
        print("telemetry off" + (f"; {removed} unsent record(s) deleted" if removed else ""))
    else:
        print("telemetry on")
    return 0


def _show() -> int:
    root = switch.telemetry_dir()
    files = outbox.pending(root)
    if not files:
        print("nothing waiting to be sent")
        return 0
    for path in files:
        record = outbox.load(path)
        if record is not None:
            print(json.dumps(record, ensure_ascii=False, indent=2))
    print(f"{len(files)} record(s) waiting in {outbox.outbox_dir(root)}", file=sys.stderr)
    return 0


def _send() -> int:
    root = switch.telemetry_dir()
    decision = switch.decide()
    if not decision.active:
        print(f"telemetry is {_status_line(decision)}; nothing sent", file=sys.stderr)
        return 1
    from .upload import send_pending

    result = send_pending(root)
    print(f"sent {result.sent}, dropped {result.dropped}, waiting {result.kept}"
          + (f" ({result.error})" if result.error else ""))
    return 0 if not result.error else 1


def _reset_id() -> int:
    root = switch.telemetry_dir()
    state = switch.State.load(root)
    state.install_id = uuid.uuid4().hex
    if not state.save():
        return _unwritable(root)
    removed = outbox.clear(root)
    print("new install id; data already sent is no longer linked to this install"
          + (f"; {removed} unsent record(s) deleted" if removed else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="finesub telemetry",
        description="Anonymous usage data: see what would be sent, send it now, or switch it off.",
    )
    commands = parser.add_subparsers(dest="command")
    status = commands.add_parser("status", help="on or off, why, and what is waiting")
    status.add_argument("--one-line", action="store_true", help=argparse.SUPPRESS)
    commands.add_parser("on", help="switch telemetry on")
    commands.add_parser("off", help="switch it off and delete what is waiting")
    commands.add_parser("show", help="print the records waiting to be sent, exactly as they would go")
    commands.add_parser("send", help="send what is waiting now")
    commands.add_parser("reset-id", help="start a new anonymous install id")
    args = parser.parse_args(argv)
    if args.command in (None, "status"):
        return _status(getattr(args, "one_line", False))
    if args.command in ("on", "off"):
        return _switch(args.command)
    if args.command == "show":
        return _show()
    if args.command == "send":
        return _send()
    return _reset_id()


if __name__ == "__main__":
    raise SystemExit(main())
