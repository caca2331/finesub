"""Pull the telemetry Worker's records to this machine, then delete them there.

    python -m tools.telemetry.pull --token-file <file holding MAINTAINER_TOKEN>
        [--out data/telemetry] [--base https://...workers.dev] [--keep] [--max-delete 20000]
    python -m tools.telemetry.pull --token-file <file> --forget <install_id>

Rows arrive in `seq` order and are appended to `<out>/records-<YYYY-MM>.jsonl`
(by the month the Worker received them, which rises with `seq`; one JSON record
per line, `finesub.jsonl` escaping, the Worker's `seq` and `received_at` added
under `_server`); the high-water `seq` goes to `<out>/cursor.json` (atomically)
before anything is deleted. A pull interrupted between appending and moving the
cursor resumes after the last whole line in the files (a torn last line is
cut), so it neither loses nor duplicates rows.

Deleting spends the free tier's write budget, which the whole Cloudflare
account shares (100k rows written a day, a deleted row counting twice: the row
and its `record_id` index entry). A run deletes at most `--max-delete` rows, in
pieces, oldest first, then stops and says so; run it again the next day for the
rest. Rows pulled earlier but still on the server (`--keep`, or a delete that
failed) are deleted first, under the same budget. `--keep` pulls without
deleting. A page the Worker fails on (5xx) is asked again at half the size,
down to one row, and the rest of the run keeps the smaller size.

`--forget <install_id>` honours a user's deletion request (the manual's
「删掉已经发出的数据」): it deletes that install's rows on the server and
rewrites the local month files without them.

Retention (owner 2026-12-13): raw records 18 months on this machine,
aggregates indefinitely; pruning the local files is by hand for now.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from finesub import jsonl

PAGE = 2000
#: 40k of the day's 100k rows written, leaving the rest to the day's inserts and the other Workers.
MAX_DELETE = 20_000


def _base_url(explicit: str | None) -> str:
    if explicit:
        return explicit.rstrip("/")
    from finesub.telemetry.upload import endpoint

    return endpoint().rsplit("/v1/", 1)[0]


def _client(token: str):
    import httpx

    from finesub.api_http import client_kwargs

    return httpx.Client(
        timeout=httpx.Timeout(60.0, connect=15.0),
        follow_redirects=False,
        headers={"X-Maintainer-Token": token, "User-Agent": "finesub-telemetry-pull"},
        **client_kwargs(),
    )


def _month_files(out: Path) -> list[Path]:
    return sorted(out.glob("records-*.jsonl"))


def _write_atomic(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8", newline="\n")
    os.replace(partial, path)


def _cursor(out: Path) -> int:
    try:
        return int(json.loads((out / "cursor.json").read_text(encoding="utf-8"))["seq"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0  # missing or torn: the files' last line says where the pull stood


def _resume_after(out: Path) -> int:
    """The highest `seq` already on disk: the cursor, or the files' last whole line when a pull stopped
    between appending and moving the cursor. Rows are appended in `seq` order and `received_at` rises with
    it, so the newest file that holds a whole line holds the highest; a last line without its newline is cut
    off first."""

    after = _cursor(out)
    for path in reversed(_month_files(out)):
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            data = data[: data.rfind(b"\n") + 1]
            os.truncate(path, len(data))  # in place: the local files are the only copy once the server deleted
        lines = data.split(b"\n")[:-1]
        if lines:
            return max(after, int(json.loads(lines[-1])["_server"]["seq"]))
    return after


def _export(client, base: str, after: int, limit: int) -> tuple[list[dict], int]:
    """A page and the page size that worked."""

    while True:
        response = client.get(f"{base}/v1/export", params={"after": after, "limit": limit})
        if response.status_code >= 500 and limit > 1:
            limit = max(1, limit // 2)
            continue
        response.raise_for_status()
        return response.json()["rows"], limit


def _delete_through(client, base: str, through: int, budget: int) -> int:
    """Delete the server's rows up to ``through``, oldest first, in pieces, at most ``budget``."""

    deleted = 0
    while deleted < budget:
        asked = min(PAGE, budget - deleted)
        response = client.post(f"{base}/v1/delete", json={"through": through, "limit": asked})
        response.raise_for_status()
        done = int(response.json().get("deleted", 0))
        deleted += done
        if done < asked:
            break
    return deleted


def pull(
    base: str, token: str, out: Path, *, keep: bool = False, max_delete: int = MAX_DELETE,
) -> tuple[int, int, bool]:
    """Returns (rows pulled, rows deleted, whether it stopped at the delete budget)."""

    out.mkdir(parents=True, exist_ok=True)
    after = _resume_after(out)
    pulled = deleted = 0
    limit = PAGE
    with _client(token) as client:
        if not keep and after:
            deleted = _delete_through(client, base, after, max_delete)
        while True:
            if not keep and deleted >= max_delete:
                return pulled, deleted, True
            rows, limit = _export(client, base, after, limit if keep else min(limit, max_delete - deleted))
            if not rows:
                break
            by_month: dict[str, list[str]] = {}
            for row in rows:
                record = json.loads(row["body"])
                record["_server"] = {"seq": row["seq"], "received_at": row["received_at"]}
                by_month.setdefault(str(row["received_at"])[:7], []).append(jsonl.dumps(record))
            for month in sorted(by_month):
                with (out / f"records-{month}.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write("\n".join(by_month[month]) + "\n")
            after = rows[-1]["seq"]
            _write_atomic(out / "cursor.json", json.dumps({"seq": after}))
            pulled += len(rows)
            if not keep:
                deleted += _delete_through(client, base, after, max_delete - deleted)
    return pulled, deleted, False


def forget(base: str, token: str, out: Path, install_id: str) -> tuple[int, int]:
    """Returns (rows deleted on the server, rows removed from the local files)."""

    with _client(token) as client:
        response = client.post(f"{base}/v1/forget", json={"install_id": install_id})
        response.raise_for_status()
        remote = int(response.json().get("deleted", 0))
    local = 0
    for path in _month_files(out):
        lines = jsonl.lines(path.read_text(encoding="utf-8"))
        kept = [line for line in lines if json.loads(line).get("install_id") != install_id]
        if len(kept) != len(lines):
            local += len(lines) - len(kept)
            _write_atomic(path, "".join(line + "\n" for line in kept))
    return remote, local


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/telemetry"))
    parser.add_argument("--base", help="the Worker's origin; default: the address the client sends to")
    parser.add_argument("--keep", action="store_true", help="pull without deleting on the server")
    parser.add_argument("--max-delete", type=int, default=MAX_DELETE,
                        help=f"stop once this many rows were deleted on the server (default {MAX_DELETE})")
    parser.add_argument("--forget", metavar="INSTALL_ID", help="delete one install's rows, there and here")
    args = parser.parse_args(argv)
    token = args.token_file.read_text(encoding="utf-8").strip()
    base = _base_url(args.base)
    if args.forget:
        remote, local = forget(base, token, args.out, args.forget)
        print(f"forgot {args.forget}: {remote} row(s) on the server, {local} here", file=sys.stderr)
        return 0
    pulled, deleted, budget = pull(base, token, args.out, keep=args.keep, max_delete=args.max_delete)
    print(f"pulled {pulled} row(s) into {args.out}; deleted {deleted} on the server", file=sys.stderr)
    if budget:
        print(f"stopped at --max-delete {args.max_delete}: more rows may wait; run again tomorrow", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
