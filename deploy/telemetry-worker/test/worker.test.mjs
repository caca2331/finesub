// The telemetry Worker's contract, run on Node's built-ins: `node --test test/` (Node >= 22.5 for node:sqlite).
// `env.DB` is a stand-in over an in-memory node:sqlite database with the parts of the
// D1 API the Worker uses (prepare / bind / run / all, batch in one transaction).

import assert from "node:assert/strict";
import { timingSafeEqual } from "node:crypto";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";

import worker, { MAX_RECORDS } from "../src/index.js";

// workerd's extension to Web Crypto; same contract (throws on unequal lengths).
if (typeof crypto.subtle.timingSafeEqual !== "function") {
  crypto.subtle.timingSafeEqual = (a, b) => timingSafeEqual(a, b);
}

const SCHEMA = readFileSync(new URL("../schema.sql", import.meta.url), "utf8");
const TOKEN = "maintainer-token";

class Statement {
  constructor(db, sql, args = []) {
    this.db = db;
    this.sql = sql;
    this.args = args;
  }
  bind(...args) {
    return new Statement(this.db, this.sql, args);
  }
  async run() {
    const info = this.db.prepare(this.sql).run(...this.args);
    return { success: true, meta: { changes: Number(info.changes) } };
  }
  async all() {
    return { results: this.db.prepare(this.sql).all(...this.args) };
  }
}

class D1 {
  constructor() {
    this.db = new DatabaseSync(":memory:");
    this.db.exec(SCHEMA);
  }
  prepare(sql) {
    return new Statement(this.db, sql);
  }
  async batch(statements) {
    this.db.exec("BEGIN");
    try {
      const results = [];
      for (const statement of statements) results.push(await statement.run());
      this.db.exec("COMMIT");
      return results;
    } catch (error) {
      this.db.exec("ROLLBACK");
      throw error;
    }
  }
}

function start({ allow = true } = {}) {
  const env = {
    DB: new D1(),
    MAINTAINER_TOKEN: TOKEN,
    RATE_LIMITER: { limit: async () => ({ success: allow }) },
  };
  async function send(method, path, { body, maintainer } = {}) {
    const headers = {};
    if (maintainer !== undefined) headers["X-Maintainer-Token"] = maintainer;
    const payload = body === undefined ? undefined : typeof body === "string" ? body : JSON.stringify(body);
    const response = await worker.fetch(new Request("https://telemetry.test" + path, { method, headers, body: payload }), env);
    return { status: response.status, body: await response.json() };
  }
  return { env, send };
}

let counter = 0;
function record(extra = {}) {
  counter += 1;
  return {
    schema: 1,
    record_id: counter.toString(16).padStart(32, "0"),
    install_id: "a".repeat(32),
    created_at: "2026-12-14T00:00:00+00:00",
    entry: "transcribe",
    llm: { calls: [{ model: "m" }] },
    ...extra,
  };
}

test("records are stored once, however often a batch is resent", async () => {
  const { send } = start();
  const batch = [record(), record()];
  assert.deepEqual((await send("POST", "/v1/records", { body: { records: batch } })).body, { stored: 2, duplicates: 0 });
  assert.deepEqual((await send("POST", "/v1/records", { body: { records: batch } })).body, { stored: 0, duplicates: 2 });
  const rows = (await send("GET", "/v1/export", { maintainer: TOKEN })).body.rows;
  assert.equal(rows.length, 2);
  assert.deepEqual(JSON.parse(rows[0].body), batch[0]);
});

test("the envelope is checked, the values are not", async () => {
  const { send } = start();
  assert.equal((await send("POST", "/v1/records", { body: "not json" })).status, 400);
  assert.equal((await send("POST", "/v1/records", { body: { records: [] } })).status, 400);
  const tooMany = Array.from({ length: MAX_RECORDS + 1 }, () => record());
  assert.equal((await send("POST", "/v1/records", { body: { records: tooMany } })).status, 400);
  assert.equal((await send("POST", "/v1/records", { body: { records: [record({ record_id: "x" })] } })).status, 400);
  const novel = record({ model: "a model nobody has heard of", new_section: { anything: 1 } });
  assert.equal((await send("POST", "/v1/records", { body: { records: [novel] } })).status, 200);
});

test("an oversized body is refused before it is parsed", async () => {
  const { send } = start();
  const huge = record({ pad: "x".repeat(300 * 1024) });
  assert.equal((await send("POST", "/v1/records", { body: { records: [huge] } })).status, 413);
});

test("the rate limiter can turn a sender away", async () => {
  const { send } = start({ allow: false });
  assert.equal((await send("POST", "/v1/records", { body: { records: [record()] } })).status, 429);
});

test("export, delete and forget are the maintainer's alone", async () => {
  const { send } = start();
  for (const path of ["/v1/export"]) {
    assert.equal((await send("GET", path)).status, 403);
    assert.equal((await send("GET", path, { maintainer: "wrong-token-same-length!" })).status, 403);
  }
  assert.equal((await send("POST", "/v1/delete", { body: { through: 9 } })).status, 403);
  assert.equal((await send("POST", "/v1/forget", { body: { install_id: "a".repeat(32) } })).status, 403);
  assert.equal((await send("GET", "/v1/nothing")).status, 404);
});

test("export pages by seq and delete removes through a seq", async () => {
  const { send } = start();
  const batch = [record(), record(), record()];
  await send("POST", "/v1/records", { body: { records: batch } });
  const first = (await send("GET", "/v1/export?after=0&limit=2", { maintainer: TOKEN })).body.rows;
  assert.equal(first.length, 2);
  const rest = (await send("GET", `/v1/export?after=${first[1].seq}`, { maintainer: TOKEN })).body.rows;
  assert.equal(rest.length, 1);
  assert.deepEqual((await send("POST", "/v1/delete", { body: { through: first[1].seq }, maintainer: TOKEN })).body, { deleted: 2 });
  const left = (await send("GET", "/v1/export", { maintainer: TOKEN })).body.rows;
  assert.deepEqual(left.map((row) => row.seq), [rest[0].seq]);
});

test("forget deletes one install's rows", async () => {
  const { send } = start();
  await send("POST", "/v1/records", { body: { records: [record(), record({ install_id: "b".repeat(32) })] } });
  const result = await send("POST", "/v1/forget", { body: { install_id: "a".repeat(32) }, maintainer: TOKEN });
  assert.deepEqual(result.body, { deleted: 1 });
});

test("a full database turns senders away with a 503, and takes them again once emptied", async () => {
  const { env, send } = start();
  env.STORAGE_LIMIT_BYTES = "1";
  assert.equal((await send("POST", "/v1/records", { body: { records: [record()] } })).status, 200);
  assert.equal((await send("POST", "/v1/records", { body: { records: [record()] } })).status, 503);
  const rows = (await send("GET", "/v1/export", { maintainer: TOKEN })).body.rows;
  assert.equal(rows.length, 1);
  await send("POST", "/v1/delete", { body: { through: rows[0].seq }, maintainer: TOKEN });
  assert.equal((await send("POST", "/v1/records", { body: { records: [record()] } })).status, 200);
});

test("the stored count follows inserts, duplicates, deletes and forgets", async () => {
  const { env, send } = start();
  const live = () => env.DB.db.prepare("SELECT live_bytes FROM stats").get().live_bytes;
  const bodies = () => env.DB.db.prepare("SELECT COALESCE(SUM(length(CAST(body AS BLOB))), 0) AS n FROM records").get().n;
  const batch = [record({ note: "naïve" }), record(), record({ install_id: "b".repeat(32) })];
  await send("POST", "/v1/records", { body: { records: batch } });
  await send("POST", "/v1/records", { body: { records: batch } });
  assert.equal(live(), bodies());
  const first = (await send("GET", "/v1/export", { maintainer: TOKEN })).body.rows[0];
  await send("POST", "/v1/delete", { body: { through: first.seq }, maintainer: TOKEN });
  assert.equal(live(), bodies());
  await send("POST", "/v1/forget", { body: { install_id: "b".repeat(32) }, maintainer: TOKEN });
  assert.equal(live(), bodies());
});

test("a delete takes at most its limit, oldest first", async () => {
  const { send } = start();
  await send("POST", "/v1/records", { body: { records: [record(), record(), record()] } });
  const rows = (await send("GET", "/v1/export", { maintainer: TOKEN })).body.rows;
  const result = await send("POST", "/v1/delete", { body: { through: rows[2].seq, limit: 2 }, maintainer: TOKEN });
  assert.deepEqual(result.body, { deleted: 2 });
  const left = (await send("GET", "/v1/export", { maintainer: TOKEN })).body.rows;
  assert.deepEqual(left.map((row) => row.seq), [rows[2].seq]);
});

test("received_at comes from the database and rises with seq", async () => {
  const { send } = start();
  await send("POST", "/v1/records", { body: { records: [record(), record()] } });
  const rows = (await send("GET", "/v1/export", { maintainer: TOKEN })).body.rows;
  assert.match(rows[0].received_at, /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/);
  assert.ok(rows[0].received_at <= rows[1].received_at);
});

test("a token header of another byte length is refused, not an error", async () => {
  const { send } = start();
  const sameCharacters = "\u00e9".repeat(TOKEN.length);
  assert.equal((await send("GET", "/v1/export", { maintainer: sameCharacters })).status, 403);
});

test("a body without Content-Length is cut off once too long", async () => {
  const { env } = start();
  const chunk = new Uint8Array(64 * 1024).fill(0x20);
  let sent = 0;
  const stream = new ReadableStream({
    pull(controller) {
      if (sent > 64) return controller.close();
      sent += 1;
      controller.enqueue(chunk);
    },
  });
  const request = new Request("https://telemetry.test/v1/records", { method: "POST", body: stream, duplex: "half" });
  const response = await worker.fetch(request, env);
  assert.equal(response.status, 413);
  assert.ok(sent < 64, `read ${sent} chunks`);
});

test("an export page stops at the byte cap but always carries one row", async () => {
  const { env, send } = start();
  const batch = [record({ pad: "x".repeat(4000) }), record({ pad: "x".repeat(4000) }), record()];
  await send("POST", "/v1/records", { body: { records: batch } });
  env.EXPORT_MAX_BYTES = "6000";
  const first = (await send("GET", "/v1/export?after=0", { maintainer: TOKEN })).body.rows;
  assert.equal(first.length, 1);
  env.EXPORT_MAX_BYTES = "10";
  const second = (await send("GET", `/v1/export?after=${first[0].seq}`, { maintainer: TOKEN })).body.rows;
  assert.equal(second.length, 1);
  const rest = (await send("GET", `/v1/export?after=${second[0].seq}`, { maintainer: TOKEN })).body.rows;
  assert.equal(rest.length, 1);
  const done = (await send("GET", `/v1/export?after=${rest[0].seq}`, { maintainer: TOKEN })).body.rows;
  assert.equal(done.length, 0);
});
