// FineSub usage telemetry collector: a D1 table of records (and one of counts), one public route,
// three maintainer routes.
//
// Public:      POST /v1/records   {"records": [record, ...]}   (finesub.telemetry.upload)
// Maintainer:  GET  /v1/export?after=<seq>&limit=<n>            (tools/telemetry/pull.py)
//              POST /v1/delete    {"through": <seq>, "limit"?}  the oldest rows up to seq, DELETE_LIMIT at most
//              POST /v1/forget    {"install_id": "<hex>"}       a user's deletion request
//
// What it checks is the envelope, not the values (owner 2026-12-13: names and
// numbers are stored as sent, so a new model or switch needs no deployment):
// a JSON object of 1..MAX_RECORDS records, each with a 32-hex record_id and
// install_id, an integer schema and a created_at string, within MAX_BODY_BYTES.
// A record id already stored is ignored, so a client that resends a batch whose
// answer it never saw does not count twice.
//
// No IP is stored. The rate limiter keys on the connecting address for the
// moment of the request only; the deployment turns request logs off
// (wrangler.jsonc).
//
// The free tier is the account's, shared with other Workers (README.md):
// - Past STORAGE_LIMIT_BYTES of stored bodies the public route answers 503 (the
//   client keeps its records for a later day) instead of filling the database.
//   The count is the `stats` row, kept with every insert and delete: SQLite does
//   not shrink its file when rows are deleted, so the file's size would stay
//   past the limit after the maintainer emptied the table.
// - A request body is read in pieces and refused once past MAX_BODY_BYTES,
//   before it is parsed or the database is touched.
// - An export page stops at EXPORT_MAX_BYTES of bodies and a delete at
//   DELETE_LIMIT rows: one request's CPU time (10 ms on the free plan) and the
//   day's row writes stay bounded.
// An env var of the same name overrides STORAGE_LIMIT_BYTES or
// EXPORT_MAX_BYTES (the tests do).

export const MAX_BODY_BYTES = 256 * 1024 + 1024;
export const MAX_RECORDS = 20;
export const EXPORT_LIMIT = 2000;
export const EXPORT_MAX_BYTES = 2 * 1024 * 1024;
export const DELETE_LIMIT = 2000;
// Bodies only; the table's indexes and free pages come on top, within D1's 500 MB a database.
export const STORAGE_LIMIT_BYTES = 300 * 1024 * 1024;
const HEX32 = /^[0-9a-f]{32}$/;
// The database's clock, not the isolate's: `received_at` then rises with `seq`.
const NOW = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')";
const BODY_BYTES = "length(CAST(body AS BLOB))";

function json(status, body) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}

function isRecord(value) {
  return (
    value !== null &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    typeof value.record_id === "string" &&
    HEX32.test(value.record_id) &&
    typeof value.install_id === "string" &&
    HEX32.test(value.install_id) &&
    Number.isInteger(value.schema) &&
    typeof value.created_at === "string" &&
    value.created_at.length <= 40
  );
}

async function readBody(request) {
  const declared = Number(request.headers.get("Content-Length") || "0");
  if (declared > MAX_BODY_BYTES) return { error: 413 };
  // In pieces: a body without Content-Length (chunked) is refused once too long, not after it was all held.
  const chunks = [];
  let total = 0;
  if (request.body) {
    const reader = request.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > MAX_BODY_BYTES) {
        await reader.cancel();
        return { error: 413 };
      }
      chunks.push(value);
    }
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    return { value: JSON.parse(new TextDecoder().decode(bytes)) };
  } catch {
    return { error: 400 };
  }
}

async function maintainerOnly(request, env) {
  const token = env.MAINTAINER_TOKEN;
  if (!token) return false;
  // Digests, not the strings: equal lengths whatever was sent, so neither the token's length leaks nor a
  // header whose UTF-8 is longer than its characters makes the comparison throw.
  const encoder = new TextEncoder();
  const given = request.headers.get("X-Maintainer-Token") || "";
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(given)),
    crypto.subtle.digest("SHA-256", encoder.encode(token)),
  ]);
  return crypto.subtle.timingSafeEqual(a, b);
}

async function storedBytes(env) {
  const { results } = await env.DB.prepare("SELECT live_bytes FROM stats WHERE id = 1").all();
  return results.length ? Number(results[0].live_bytes) : 0;
}

async function receive(request, env) {
  if (env.RATE_LIMITER) {
    const key = request.headers.get("CF-Connecting-IP") || "unknown";
    const { success } = await env.RATE_LIMITER.limit({ key });
    if (!success) return json(429, { error: "slow down" });
  }
  const body = await readBody(request);
  if (body.error) return json(body.error, { error: body.error === 413 ? "too large" : "not JSON" });
  const records = body.value && body.value.records;
  if (!Array.isArray(records) || records.length === 0 || records.length > MAX_RECORDS) {
    return json(400, { error: `records: 1..${MAX_RECORDS} objects` });
  }
  if (!records.every(isRecord)) return json(400, { error: "malformed record" });
  const limit = Number(env.STORAGE_LIMIT_BYTES) || STORAGE_LIMIT_BYTES;
  if ((await storedBytes(env)) > limit) return json(503, { error: "full" });
  const insert = env.DB.prepare(
    "INSERT OR IGNORE INTO records (record_id, install_id, received_at, schema_version, entry, body) " +
      `VALUES (?, ?, ${NOW}, ?, ?, ?)`,
  );
  const bodies = records.map((record) => JSON.stringify(record));
  const results = await env.DB.batch(
    records.map((record, index) =>
      insert.bind(
        record.record_id,
        record.install_id,
        record.schema,
        typeof record.entry === "string" ? record.entry.slice(0, 40) : null,
        bodies[index],
      ),
    ),
  );
  const encoder = new TextEncoder();
  let stored = 0;
  let added = 0;
  results.forEach((result, index) => {
    if (result.meta && result.meta.changes) {
      stored += 1;
      added += encoder.encode(bodies[index]).byteLength;
    }
  });
  if (added) await env.DB.prepare("UPDATE stats SET live_bytes = live_bytes + ? WHERE id = 1").bind(added).run();
  return json(200, { stored, duplicates: records.length - stored });
}

async function exportRows(url, env) {
  const after = Math.max(0, Number.parseInt(url.searchParams.get("after") || "0", 10) || 0);
  const asked = Number.parseInt(url.searchParams.get("limit") || String(EXPORT_LIMIT), 10) || EXPORT_LIMIT;
  const limit = Math.min(Math.max(1, asked), EXPORT_LIMIT);
  // Sizes first, bodies second: the page ends where the bodies pass the cap (at least one row).
  const sizes = await env.DB.prepare(`SELECT seq, ${BODY_BYTES} AS size FROM records WHERE seq > ? ORDER BY seq LIMIT ?`)
    .bind(after, limit)
    .all();
  const cap = Number(env.EXPORT_MAX_BYTES) || EXPORT_MAX_BYTES;
  let through = after;
  let total = 0;
  for (const row of sizes.results) {
    if (through > after && total + row.size > cap) break;
    total += row.size;
    through = row.seq;
  }
  if (through === after) return json(200, { rows: [] });
  const { results } = await env.DB.prepare(
    "SELECT seq, received_at, body FROM records WHERE seq > ? AND seq <= ? ORDER BY seq",
  )
    .bind(after, through)
    .all();
  return json(200, { rows: results });
}

// Delete `where` (binding `args`) and take its bodies off the stored count, in one transaction.
async function deleteWhere(env, where, args) {
  const results = await env.DB.batch([
    env.DB.prepare(
      `UPDATE stats SET live_bytes = max(0, live_bytes - (SELECT COALESCE(SUM(${BODY_BYTES}), 0) FROM records ` +
        `WHERE seq IN (${where}))) WHERE id = 1`,
    ).bind(...args),
    env.DB.prepare(`DELETE FROM records WHERE seq IN (${where})`).bind(...args),
  ]);
  return (results[1].meta && results[1].meta.changes) || 0;
}

async function deleteThrough(request, env) {
  const body = await readBody(request);
  const through = body.value && body.value.through;
  if (!Number.isInteger(through) || through < 0) return json(400, { error: "through: a seq" });
  const asked = body.value.limit;
  const limit = Number.isInteger(asked) && asked > 0 ? Math.min(asked, DELETE_LIMIT) : DELETE_LIMIT;
  const deleted = await deleteWhere(env, "SELECT seq FROM records WHERE seq <= ? ORDER BY seq LIMIT ?", [through, limit]);
  return json(200, { deleted });
}

async function forget(request, env) {
  const body = await readBody(request);
  const installId = body.value && body.value.install_id;
  if (typeof installId !== "string" || !HEX32.test(installId)) return json(400, { error: "install_id" });
  // A full scan: rare, and an index on install_id would cost a row write on every insert and delete.
  const deleted = await deleteWhere(env, "SELECT seq FROM records WHERE install_id = ?", [installId]);
  return json(200, { deleted });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    try {
      if (url.pathname === "/v1/records" && request.method === "POST") return await receive(request, env);
      const maintainerRoute =
        (url.pathname === "/v1/export" && request.method === "GET") ||
        (url.pathname === "/v1/delete" && request.method === "POST") ||
        (url.pathname === "/v1/forget" && request.method === "POST");
      if (!maintainerRoute) return json(404, { error: "not found" });
      if (!(await maintainerOnly(request, env))) return json(403, { error: "maintainer only" });
      if (url.pathname === "/v1/export") return await exportRows(url, env);
      if (url.pathname === "/v1/delete") return await deleteThrough(request, env);
      return await forget(request, env);
    } catch {
      return json(500, { error: "internal" });
    }
  },
};
