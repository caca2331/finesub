"""`tools/telemetry/pull.py` against a stand-in Worker (not in the default suite: `tools/`)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from tools.telemetry import pull


def test_pull_appends_by_month_moves_the_cursor_and_deletes(tmp_path: Path, monkeypatch) -> None:
    rows = [
        {"seq": seq, "received_at": f"2026-{month}-01T00:00:00Z", "body": json.dumps({"record_id": f"r{seq}"})}
        for seq, month in ((1, "11"), (2, "12"), (3, "12"))
    ]
    deleted: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Maintainer-Token"] == "t"
        if request.url.path == "/v1/export":
            after = int(request.url.params["after"])
            return httpx.Response(200, json={"rows": [row for row in rows if row["seq"] > after]})
        through = json.loads(request.content)["through"]
        deleted.append(through)
        return httpx.Response(200, json={"deleted": sum(1 for row in rows if row["seq"] <= through)})

    monkeypatch.setattr(pull, "_client", lambda token: httpx.Client(
        transport=httpx.MockTransport(handler), headers={"X-Maintainer-Token": token}))
    assert pull.pull("https://w.test", "t", tmp_path) == (3, 3, False)
    assert deleted == [3]
    assert json.loads((tmp_path / "cursor.json").read_text())["seq"] == 3
    december = (tmp_path / "records-2026-12.jsonl").read_text().splitlines()
    assert [json.loads(line)["_server"]["seq"] for line in december] == [2, 3]


class _Worker:
    """A stand-in Worker over ``rows``: export pages, delete, forget, and optionally a 5xx for big pages."""

    def __init__(self, count: int, *, fail_above: int = 0) -> None:
        self.rows = [{"seq": seq, "received_at": "2026-12-01T00:00:00Z",
                      "body": json.dumps({"record_id": f"r{seq}", "install_id": "a" if seq % 2 else "b"})}
                     for seq in range(1, count + 1)]
        self.fail_above = fail_above
        self.limits: list[int] = []
        self.deletes: list[int] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/export":
            after, limit = int(request.url.params["after"]), int(request.url.params["limit"])
            self.limits.append(limit)
            if self.fail_above and limit > self.fail_above:
                return httpx.Response(500, json={"error": "internal"})
            return httpx.Response(200, json={"rows": [row for row in self.rows if row["seq"] > after][:limit]})
        body = json.loads(request.content)
        if request.url.path == "/v1/forget":
            before = len(self.rows)
            self.rows = [row for row in self.rows if json.loads(row["body"])["install_id"] != body["install_id"]]
            return httpx.Response(200, json={"deleted": before - len(self.rows)})
        gone = [row for row in self.rows if row["seq"] <= body["through"]][: body.get("limit", 2000)]
        self.rows = [row for row in self.rows if row not in gone]
        self.deletes.append(len(gone))
        return httpx.Response(200, json={"deleted": len(gone)})


def _serve(monkeypatch, worker: _Worker) -> None:
    monkeypatch.setattr(pull, "_client", lambda token: httpx.Client(transport=httpx.MockTransport(worker)))


def test_pull_stops_at_the_delete_budget_and_the_next_run_goes_on(tmp_path: Path, monkeypatch) -> None:
    worker = _Worker(5)
    _serve(monkeypatch, worker)
    assert pull.pull("https://w.test", "t", tmp_path, max_delete=3) == (3, 3, True)
    assert pull.pull("https://w.test", "t", tmp_path, max_delete=3) == (2, 2, False)
    lines = (tmp_path / "records-2026-12.jsonl").read_text().splitlines()
    assert [json.loads(line)["_server"]["seq"] for line in lines] == [1, 2, 3, 4, 5]


def test_a_failing_page_is_asked_again_at_half_the_size(tmp_path: Path, monkeypatch) -> None:
    worker = _Worker(3, fail_above=500)
    _serve(monkeypatch, worker)
    assert pull.pull("https://w.test", "t", tmp_path, keep=True)[0] == 3
    assert worker.limits[:3] == [2000, 1000, 500]


def test_a_pull_stopped_before_its_cursor_moved_neither_loses_nor_duplicates(tmp_path: Path, monkeypatch) -> None:
    worker = _Worker(4)
    _serve(monkeypatch, worker)
    month = tmp_path / "records-2026-12.jsonl"
    month.write_text(
        json.dumps({"record_id": "r1", "_server": {"seq": 1}}) + "\n"
        + json.dumps({"record_id": "r2", "_server": {"seq": 2}}) + "\n" + '{"record_id": "r3", "_ser',
        encoding="utf-8",
    )
    pull.pull("https://w.test", "t", tmp_path, keep=True)
    seqs = [json.loads(line)["_server"]["seq"] for line in month.read_text().splitlines()]
    assert seqs == [1, 2, 3, 4]


def test_forget_removes_an_install_there_and_here(tmp_path: Path, monkeypatch) -> None:
    worker = _Worker(4)
    _serve(monkeypatch, worker)
    pull.pull("https://w.test", "t", tmp_path, keep=True)
    assert pull.forget("https://w.test", "t", tmp_path, "a") == (2, 2)
    left = [json.loads(line)["install_id"] for line in (tmp_path / "records-2026-12.jsonl").read_text().splitlines()]
    assert left == ["b", "b"]


def test_rows_pulled_but_left_on_the_server_are_deleted_under_the_budget(tmp_path: Path, monkeypatch) -> None:
    worker = _Worker(6)
    _serve(monkeypatch, worker)
    pull.pull("https://w.test", "t", tmp_path, keep=True)
    assert len(worker.rows) == 6
    assert pull.pull("https://w.test", "t", tmp_path, max_delete=4) == (0, 4, True)
    assert pull.pull("https://w.test", "t", tmp_path, max_delete=4) == (0, 2, False)
    assert worker.rows == []


def test_a_record_with_a_line_separator_survives_pull_and_forget(tmp_path: Path, monkeypatch) -> None:
    worker = _Worker(2)
    worker.rows[0]["body"] = json.dumps({"record_id": "r1", "install_id": "a", "model": "x\u2028y"})
    _serve(monkeypatch, worker)
    pull.pull("https://w.test", "t", tmp_path, keep=True)
    assert pull.forget("https://w.test", "t", tmp_path, "a") == (1, 1)
    left = (tmp_path / "records-2026-12.jsonl").read_text(encoding="utf-8").split("\n")
    assert [json.loads(line)["install_id"] for line in left if line] == ["b"]


def test_a_torn_cursor_and_an_empty_newer_month_do_not_duplicate(tmp_path: Path, monkeypatch) -> None:
    worker = _Worker(3)
    _serve(monkeypatch, worker)
    (tmp_path / "records-2026-12.jsonl").write_text(
        json.dumps({"record_id": "r1", "_server": {"seq": 1}}) + "\n", encoding="utf-8")
    (tmp_path / "records-2027-01.jsonl").write_text('{"record_id": "r2", "_ser', encoding="utf-8")
    (tmp_path / "cursor.json").write_text('{"se', encoding="utf-8")
    pull.pull("https://w.test", "t", tmp_path, keep=True)
    seqs = [json.loads(line)["_server"]["seq"]
            for line in (tmp_path / "records-2026-12.jsonl").read_text().splitlines()]
    assert seqs == [1, 2, 3]
